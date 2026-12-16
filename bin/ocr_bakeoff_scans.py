#!/usr/bin/env python3
"""
Draw the OCR bake-off's scan set for the hand check (Trello JnXFTlbK).

Operator decisions, 2026-12-06:

* **30 scans, 5 from each of six groups** (``GROUPS``): The Journal of
  Mycology (1885–1908), Persoonia vols 1–19 (Naturalis), Cryptogamie
  Mycologie before 1995 and its predecessor Revue de Mycologie
  (French), Sydowia (German/Latin), Mycotaxon
  (mykoweb, Ingenta), and the old bulletins and monographs on mykoweb.
* **4 consecutive pages per scan**, starting at a seeded random page
  whose window holds text the v4 model labelled Nomenclature or
  Description.  A document with no v4 annotation (Persoonia, the
  Internet Archive Cryptogamie issues) is aimed by taxonomic markers
  in its PDF's own text layer instead (``text_layer_weights``,
  operator, 2026-12-06); any window when neither finds a page.  Each
  manifest entry records which: ``window`` is ``annotation``,
  ``text layer`` or ``random``.
* **At least 140 DPI**: every page of the window must be a page-sized
  image of at least 140 DPI; a candidate that fails is skipped, with
  its reason, and the next one in the seeded order is tried.

``skol_dev`` does not mark scans, so each candidate is checked: a page
counts as scanned when one image covers most of it.

Output under ``--out-dir``:

* ``pdfs/<stem>.pdf``: the 4-page excerpt, the page images untouched;
* ``baseline/<stem>.txt``: today's ``article.txt`` for those pages;
* ``pages/<stem>/page-NNN.png``: each page rendered for transcription,
  NNN the page number in the original PDF;
* ``manifest.json`` (``ocr_bakeoff_manifest``), each entry with
  ``group``, ``dpi`` and ``source_pages`` [first, last];
* ``scans.json``: the draw's settings, the chosen ids per group and
  every skipped candidate with its reason.

Usage::

    ocr_bakeoff_scans.py --out-dir /data/skol/ocr-bakeoff/scans30 \\
        --seed 20261206
"""

import argparse
import json
import random
import re
import sys
import urllib.error
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from env_config import common_parser, get_env_config
from ocr_bakeoff_fetch import Couch, stem_for, write_manifest

# In draw order.
GROUPS: Tuple[str, ...] = ('jmycology', 'persoonia', 'cryptogamie',
                           'sydowia', 'mycotaxon', 'bulletins')
PER_GROUP = 5
WINDOW_PAGES = 4
MIN_DPI = 140.0
# An image covering at least this share of the page makes it a scan.
SCAN_COVERAGE = 0.75
RENDER_DPI = 200
ANN_DB = 'skol_exp_production_v4_01_00_ann_combined'
TAXONOMIC_LABELS = ('Nomenclature', 'Description')
# Before this year, a journal's PDFs are scans of print.
PRINT_ERA_END = 1995
PERSOONIA_LAST_SCANNED_VOLUME = 19
# mykoweb journals that are not old bulletins: either in a group of
# their own or not scans.
NOT_BULLETINS = frozenset({'Mycotaxon', 'Sydowia', 'Persoonia',
                           'California Fungi', 'Omphalina',
                           'Funga Nordica'})

PDF = 'article.pdf'
TEXT = 'article.txt'
ANN = 'article.txt.ann'
MARKER = re.compile(r'--- PDF Page (\d+)\b[^\n]*?---')
MARKER_LINE = re.compile(r'^[ \t]*--- PDF Page (\d+)\b[^\n]*---[ \t]*$',
                         re.M)
YEDDA_SPAN = re.compile(r'\[@(.*?)#([A-Za-z][\w-]*)\*\]', re.S)
# Text that marks a taxonomic page, for documents with no annotation:
# each match counts once.  English, French, German and Latin.
TAXONOMIC_MARKERS: Tuple['re.Pattern[str]', ...] = tuple(
    re.compile(pattern, re.I) for pattern in (
        # New names.
        r'\b(?:gen|sp|spec|comb|var|f|fam|stat|subsp)\.\s*nov\b'
        r'|\b(?:species|genus|varietas|forma)\s+nova\b'
        r'|\bnov\.\s*(?:sp|gen|comb|var)\b',
        # Types.
        r'\b(?:holo|iso|lecto|neo|epi)typ(?:us|e)\b'
        r'|\btyp(?:us|e)\s*[:.]',
        # Material examined.
        r'\b(?:specimens?|collections?|material)\s+(?:examined|studied)\b'
        r'|\bmatériel\s+(?:étudié|examiné)'
        r'|\buntersuchte\s+(?:kollektionen|belege|exemplare'
        r'|aufsammlungen)\b',
        # Measurements: 8-10 x 5-6 µm.
        r'\d\s*[×x]\s*\(?\d[\d.,()\s–-]{0,12}(?:µm|μm|µ|μ)',
        # Morphology.
        r'\b(?:pileus|pilei|pileo|lamell(?:ae|is|en|a)|stipe|stipite'
        r'|stiel|chapeau|lames|hut|spores|sporen?|sporis|basidi(?:a|um|is)'
        r'|basides|\w*cystid\w*|conidi\w*|asci|ascus|ascospor\w*'
        r'|hyph(?:ae|is))\b',
    ))
# A page counts when it has at least this many markers, and at least
# this share of the best page's count.
MIN_PAGE_MARKERS = 3
STRONG_SHARE = 0.5


@dataclass
class ScanCheck:
    """How many of the window's ``pages`` are page-sized images, and the
    lowest of their resolutions (None when no page is)."""
    pages: int
    image_pages: int
    dpi: Optional[float]

    @property
    def is_scan(self) -> bool:
        """Every page of the window is a scanned image."""
        return self.pages > 0 and self.image_pages == self.pages


def _year(row: Dict[str, Any]) -> Optional[int]:
    match = re.match(r'\d{4}', str(row.get('year') or ''))
    return int(match.group(0)) if match else None


def _volume(row: Dict[str, Any]) -> Optional[int]:
    match = re.match(r'\d+', str(row.get('volume') or ''))
    return int(match.group(0)) if match else None


def group_of(row: Dict[str, Any]) -> Optional[str]:
    """The group of a ``_find`` row (``_id``, ``meta``, ``journal``,
    ``year``, ``volume``), or None."""
    meta = row.get('meta') or {}
    journal = row.get('journal') or meta.get('journal')
    source = meta.get('source')
    year = _year(row)
    if journal == 'The Journal of Mycology':
        return 'jmycology'
    if source == 'naturalis':
        volume = _volume(row)
        if volume is not None and volume <= PERSOONIA_LAST_SCANNED_VOLUME:
            return 'persoonia'
        return None
    if (journal in ('Cryptogamie, Mycologie', 'Cryptogamie Mycologie',
                    'Revue de Mycologie')
            and year is not None and year < PRINT_ERA_END):
        return 'cryptogamie'
    if journal == 'Sydowia':
        return 'sydowia'
    if journal == 'Mycotaxon' and source in ('mykoweb', 'ingenta'):
        return 'mycotaxon'
    if (source == 'mykoweb' and journal not in NOT_BULLETINS
            and year is not None and year < PRINT_ERA_END):
        return 'bulletins'
    return None


def candidates_by_group(rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Every group, with the sorted ids of its rows."""
    found: Dict[str, List[str]] = {group: [] for group in GROUPS}
    for row in rows:
        group = group_of(row)
        if group is not None:
            found[group].append(str(row['_id']))
    return {group: sorted(ids) for group, ids in found.items()}


def draw_order(ids: List[str], seed: int, group: str) -> List[str]:
    """``ids`` shuffled by a generator seeded from ``seed`` and
    ``group``; the same for the same arguments."""
    order = sorted(ids)
    random.Random(f'{seed}:{group}').shuffle(order)
    return order


def split_pages(article_txt: str) -> Dict[int, str]:
    """Text per PDF page, keyed by the ``--- PDF Page N ...`` markers;
    the marker lines themselves are left out."""
    markers = list(MARKER_LINE.finditer(article_txt))
    pages: Dict[int, str] = {}
    for i, marker in enumerate(markers):
        end = (markers[i + 1].start() if i + 1 < len(markers)
               else len(article_txt))
        pages[int(marker.group(1))] = article_txt[marker.end():end].strip()
    return pages


def text_layer_weights(pdf: bytes) -> Dict[int, int]:
    """Weights for ``choose_window`` from the PDF's own text layer, for
    a document with no v4 annotation: each page's count of taxonomic
    markers (``TAXONOMIC_MARKERS``), keeping only the strong pages:
    at least ``MIN_PAGE_MARKERS`` and ``STRONG_SHARE`` of the best."""
    counts: Dict[int, int] = {}
    with pymupdf.open(stream=pdf, filetype='pdf') as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text()
            counts[number] = sum(len(marker.findall(text))
                                 for marker in TAXONOMIC_MARKERS)
    best = max(counts.values(), default=0)
    floor = max(MIN_PAGE_MARKERS, best * STRONG_SHARE)
    return {n: c for n, c in counts.items() if c >= floor}


def taxonomic_pages(ann: str) -> Dict[int, int]:
    """Characters labelled Nomenclature or Description per PDF page, in
    a YEDDA ``article.txt.ann``; pages without any are left out."""
    weights: Dict[int, int] = {}
    page = 0

    def walk(text: str, counted: bool) -> None:
        nonlocal page
        pos = 0
        for marker in MARKER.finditer(text):
            if counted:
                _add(weights, page, marker.start() - pos)
            page = int(marker.group(1))
            pos = marker.end()
        if counted:
            _add(weights, page, len(text) - pos)

    pos = 0
    for span in YEDDA_SPAN.finditer(ann):
        walk(ann[pos:span.start()], False)
        walk(span.group(1), span.group(2) in TAXONOMIC_LABELS)
        pos = span.end()
    walk(ann[pos:], False)
    weights.pop(0, None)
    return weights


def _add(weights: Dict[int, int], page: int, chars: int) -> None:
    if chars > 0:
        weights[page] = weights.get(page, 0) + chars


def choose_window(weights: Dict[int, int], n_pages: int, size: int,
                  rng: random.Random) -> int:
    """The first page of a ``size``-page window: chosen by ``rng`` among
    the windows holding a page with weight, or among all windows when
    none does.  ValueError when ``n_pages < size``."""
    if n_pages < size:
        raise ValueError(f'{n_pages} pages, fewer than {size}')
    starts = list(range(1, n_pages - size + 2))
    holding = [s for s in starts
               if any(weights.get(p, 0) > 0 for p in range(s, s + size))]
    return rng.choice(holding or starts)


def check_scan(pdf: bytes, first: int, size: int) -> ScanCheck:
    """``ScanCheck`` for pages ``first`` .. ``first + size - 1``
    (1-based) of ``pdf``."""
    image_pages = 0
    dpis: List[float] = []
    with pymupdf.open(stream=pdf, filetype='pdf') as doc:
        for index in range(first - 1, first - 1 + size):
            page = doc[index]
            page_area = page.rect.width * page.rect.height
            # Page-sized images; Internet Archive PDFs layer a
            # low-resolution background under a full-resolution one, so
            # the page's resolution is its sharpest layer's.
            layers: List[float] = []
            for info in page.get_image_info():
                rect = pymupdf.Rect(info['bbox'])
                if not page_area or (rect.width * rect.height / page_area
                                     < SCAN_COVERAGE):
                    continue
                # Measure along the longer side, so a rotated page still
                # compares pixels with the matching length.
                pixels = max(info['width'], info['height'])
                inches = max(rect.width, rect.height) / 72
                layers.append(pixels / inches)
            if layers:
                image_pages += 1
                dpis.append(max(layers))
    return ScanCheck(size, image_pages, min(dpis) if dpis else None)


def excerpt_pdf(pdf: bytes, first: int, size: int) -> bytes:
    """A PDF of pages ``first`` .. ``first + size - 1`` (1-based)."""
    with pymupdf.open(stream=pdf, filetype='pdf') as src:
        out = pymupdf.open()
        out.insert_pdf(src, from_page=first - 1, to_page=first + size - 2)
        data: bytes = out.tobytes()
        out.close()
    return data


def render_pages(pdf: bytes, out_dir: Path, first: int,
                 dpi: int = RENDER_DPI) -> List[Path]:
    """Each page of ``pdf`` as ``out_dir/page-NNN.png``, numbered from
    ``first``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    with pymupdf.open(stream=pdf, filetype='pdf') as doc:
        for offset, page in enumerate(doc):
            path = out_dir / f'page-{first + offset:03d}.png'
            page.get_pixmap(dpi=dpi).save(path)
            paths.append(path)
    return paths


def _annotation(couch: Any, ann_db: str, doc_id: str) -> Optional[str]:
    """The document's ``article.txt.ann``, or None if there is none."""
    try:
        data: bytes = couch.attachment(ann_db, doc_id, ANN)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return data.decode('utf-8', errors='replace')


def _page_count(pdf: bytes) -> int:
    with pymupdf.open(stream=pdf, filetype='pdf') as doc:
        count: int = doc.page_count
    return count


def _take(couch: Any, db: str, ann_db: str, doc_id: str, group: str,
          out_dir: Path, seed: int, size: int, min_dpi: float
          ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """One candidate: its manifest entry, or the reason it was skipped."""
    meta = couch.get_json(f'/{db}/{doc_id}')
    attachments = meta.get('_attachments', {})
    if PDF not in attachments:
        return None, f'no {PDF}'
    pdf: bytes = couch.attachment(db, doc_id, PDF)
    n_pages = _page_count(pdf)
    if n_pages < size:
        return None, f'fewer than {size} pages'
    ann = _annotation(couch, ann_db, doc_id)
    weights = taxonomic_pages(ann) if ann else text_layer_weights(pdf)
    window = ('annotation' if ann else
              'text layer' if weights else 'random')
    first = choose_window(weights, n_pages, size,
                          random.Random(f'{seed}:{doc_id}'))
    check = check_scan(pdf, first, size)
    if not check.is_scan or check.dpi is None:
        return None, 'not a scan'
    if check.dpi < min_dpi:
        return None, f'below {min_dpi:g} DPI'
    last = first + size - 1
    stem = stem_for(meta, 'scan')
    excerpt = excerpt_pdf(pdf, first, size)
    entry: Dict[str, Any] = {'stem': stem, 'doc_id': doc_id,
                             'pdf': f'pdfs/{stem}.pdf'}
    (out_dir / 'pdfs').mkdir(parents=True, exist_ok=True)
    (out_dir / entry['pdf']).write_bytes(excerpt)
    if TEXT in attachments:
        text: bytes = couch.attachment(db, doc_id, TEXT)
        pages = split_pages(text.decode('utf-8', errors='replace'))
        entry['text'] = f'baseline/{stem}.txt'
        (out_dir / 'baseline').mkdir(parents=True, exist_ok=True)
        (out_dir / entry['text']).write_text(
            '\n\n'.join(pages.get(p, '') for p in range(first, last + 1))
            + '\n', encoding='utf-8')
    render_pages(excerpt, out_dir / 'pages' / stem, first)
    entry.update({'scan': True, 'group': group, 'window': window,
                  'dpi': round(check.dpi, 1),
                  'source_pages': [first, last]})
    return entry, None


def select(couch: Any, db: str, ann_db: str,
           by_group: Dict[str, List[str]], out_dir: Path, seed: int,
           per_group: int = PER_GROUP, size: int = WINDOW_PAGES,
           min_dpi: float = MIN_DPI
           ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch, check and excerpt candidates in each group's draw order
    until ``per_group`` are taken; returns the manifest entries and the
    skipped candidates (``group``, ``doc_id``, ``reason``)."""
    entries: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for group in GROUPS:
        taken = 0
        for doc_id in draw_order(by_group.get(group, []), seed, group):
            if taken >= per_group:
                break
            entry, reason = _take(couch, db, ann_db, doc_id, group,
                                  out_dir, seed, size, min_dpi)
            if entry is None:
                skipped.append({'group': group, 'doc_id': doc_id,
                                'reason': reason})
                print(f'{group}: skip {doc_id}: {reason}', flush=True)
                continue
            entries.append(entry)
            taken += 1
            print(f'{group}: {doc_id} -> {entry["stem"]} pages '
                  f'{entry["source_pages"]} at {entry["dpi"]} DPI',
                  flush=True)
    return entries, skipped


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Draw the OCR bake-off scan set for the hand check '
                    '(Trello JnXFTlbK).')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=None,
                        help='seed for the draw (default: chosen and '
                             'recorded in scans.json)')
    parser.add_argument('--per-group', type=int, default=PER_GROUP,
                        help=f'scans per group (default {PER_GROUP})')
    parser.add_argument('--pages', type=int, default=WINDOW_PAGES,
                        help=f'pages per scan (default {WINDOW_PAGES})')
    parser.add_argument('--min-dpi', type=float, default=MIN_DPI,
                        help=f'lowest page resolution (default '
                             f'{MIN_DPI:g})')
    parser.add_argument('--ann-db', default=ANN_DB,
                        help=f'CouchDB with the v4 article.txt.ann '
                             f'(default {ANN_DB})')
    return parser


def _rows(couch: Any, db: str) -> List[Dict[str, Any]]:
    """``_id``, ``meta``, ``journal``, ``year`` and ``volume`` of every
    document with ``article.pdf``."""
    reply = couch.post_json(
        f'/{db}/_find',
        {'selector': {'_attachments.article\\.pdf': {'$exists': True}},
         'fields': ['_id', 'meta', 'journal', 'year', 'volume'],
         'limit': 1_000_000})
    rows: List[Dict[str, Any]] = reply['docs']
    return rows


def main(argv: Optional[List[str]] = None, couch: Any = None) -> int:
    """Draw the set and write it; 0 on success.  ``couch`` replaces the
    client built from the ingest settings, for tests."""
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    db = config.get('ingest_db_name') or 'skol_dev'
    out_dir: Path = args.out_dir
    if (out_dir / 'manifest.json').exists():
        print(f'{out_dir / "manifest.json"} exists; not overwriting',
              file=sys.stderr)
        return 1
    if couch is None:
        couch = Couch(config['ingest_url'], config['ingest_username'],
                      config['ingest_password'])
    seed = (args.seed if args.seed is not None
            else random.SystemRandom().randrange(2 ** 31))
    by_group = candidates_by_group(_rows(couch, db))
    out_dir.mkdir(parents=True, exist_ok=True)
    entries, skipped = select(couch, db, args.ann_db, by_group, out_dir,
                              seed, args.per_group, args.pages,
                              args.min_dpi)
    chosen = {group: [e['doc_id'] for e in entries if e['group'] == group]
              for group in GROUPS}
    for group, ids in chosen.items():
        if len(ids) < args.per_group:
            print(f'{group}: short, {len(ids)} of {args.per_group} '
                  f'({len(by_group[group])} candidates)', file=sys.stderr)
    record = {'database': db, 'ann_db': args.ann_db, 'seed': seed,
              'per_group': args.per_group, 'pages': args.pages,
              'min_dpi': args.min_dpi,
              'candidates': {g: len(ids) for g, ids in by_group.items()},
              'chosen': chosen, 'skipped': skipped,
              'drawn_at': datetime.now(timezone.utc).isoformat()}
    (out_dir / 'scans.json').write_text(json.dumps(record, indent=1) + '\n',
                                        encoding='utf-8')
    write_manifest(out_dir, entries)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
