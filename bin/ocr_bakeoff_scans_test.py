"""Tests for bin/ocr_bakeoff_scans.py.

PDFs are built with PyMuPDF: a "scan" page is one grey image covering
the US-letter page (612 x 792 pt), so an image W pixels wide is
W / 8.5 DPI; a "digital" page carries text only.  CouchDB is a fake.
"""

import io
import json
import random
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_manifest import load_manifest  # noqa: E402
from ocr_bakeoff_scans import (  # noqa: E402
    ANN_DB, GROUPS, ScanCheck, build_parser, candidates_by_group,
    check_scan, choose_window, draw_order, excerpt_pdf, group_of, main,
    render_pages, select, split_pages, taxonomic_pages,
    text_layer_weights)

WIDTH_150_DPI = 1275   # 8.5 in x 150
WIDTH_40_DPI = 340     # 8.5 in x 40


def scan_pdf(pages: int, width_px: int = WIDTH_150_DPI,
             digital: Optional[List[int]] = None) -> bytes:
    """``pages`` scanned pages; the 1-based pages in ``digital`` carry
    text instead (and a small logo image)."""
    doc = pymupdf.open()
    height_px = round(width_px * 792 / 612)
    pix = pymupdf.Pixmap(pymupdf.csGRAY,
                         pymupdf.IRect(0, 0, width_px, height_px), False)
    pix.clear_with(200)
    logo = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 50, 50),
                          False)
    logo.clear_with(0)
    for number in range(1, pages + 1):
        page = doc.new_page(width=612, height=792)
        if digital and number in digital:
            page.insert_text((72, 72), f'text of page {number}')
            page.insert_image(pymupdf.Rect(72, 100, 122, 150), pixmap=logo)
        else:
            page.insert_image(page.rect, pixmap=pix)
    data: bytes = doc.tobytes()
    return data


def digital_pdf(pages: int) -> bytes:
    return scan_pdf(pages, digital=list(range(1, pages + 1)))


def page_texts(doc: bytes) -> List[str]:
    with pymupdf.open(stream=doc, filetype='pdf') as pdf:
        return [page.get_text().strip() for page in pdf]


def article_txt(pages: int) -> str:
    return ''.join(f'\n--- PDF Page {n} Label {n} ---\ntext of page {n}\n'
                   for n in range(1, pages + 1))


def ann_for(pages: int, taxonomic: List[int]) -> str:
    """A YEDDA annotation: each page's marker as a Page-header span,
    then its text as Description on the ``taxonomic`` pages and
    Misc-exposition elsewhere."""
    parts = []
    for n in range(1, pages + 1):
        parts.append(f'[@--- PDF Page {n} Label {n} ---#Page-header*]\n')
        label = 'Description' if n in taxonomic else 'Misc-exposition'
        parts.append(f'[@text of page {n}#{label}*]\n')
    return ''.join(parts)


# --- groups -------------------------------------------------------------

@pytest.mark.parametrize('row, group', [
    ({'journal': 'The Journal of Mycology', 'year': 1890}, 'jmycology'),
    ({'meta': {'source': 'naturalis'}, 'volume': '12', 'year': 1984,
      'journal': 'Persoonia - Molecular Phylogeny and Evolution of Fungi'},
     'persoonia'),
    ({'meta': {'source': 'naturalis'}, 'volume': '20', 'year': 2008,
      'journal': 'Persoonia - Molecular Phylogeny and Evolution of Fungi'},
     None),
    ({'journal': 'Cryptogamie, Mycologie', 'year': 1983}, 'cryptogamie'),
    ({'journal': 'Cryptogamie, Mycologie', 'year': 1995}, None),
    ({'journal': 'Cryptogamie Mycologie', 'year': 1999}, None),
    # Its predecessor, ingested from the Internet Archive (2026-12-06).
    ({'journal': 'Revue de Mycologie', 'year': 1958}, 'cryptogamie'),
    ({'journal': 'Sydowia', 'year': 1950}, 'sydowia'),
    ({'meta': {'source': 'mykoweb', 'journal': 'Sydowia'}}, 'sydowia'),
    ({'meta': {'source': 'mykoweb'}, 'journal': 'Mycotaxon'}, 'mycotaxon'),
    ({'meta': {'source': 'ingenta'}, 'journal': 'Mycotaxon'}, 'mycotaxon'),
    ({'journal': 'Mycotaxon', 'year': 2015}, None),
    ({'meta': {'source': 'mykoweb'}, 'journal': 'Ann. Rep. NY State Mus.',
      'year': 1890}, 'bulletins'),
    ({'meta': {'source': 'mykoweb', 'type': 'literature'}, 'year': 1941,
      'journal': 'Contr. Univ. Mich. Herb.'}, 'bulletins'),
    ({'meta': {'source': 'mykoweb'}, 'year': 1941}, 'bulletins'),
    ({'meta': {'source': 'mykoweb'}, 'journal': 'California Fungi'}, None),
    ({'meta': {'source': 'mykoweb'}, 'journal': 'Omphalina',
      'year': 1980}, None),
    ({'meta': {'source': 'mykoweb'}, 'journal': 'Bull. Torrey bot. Club'},
     None),
    ({'meta': {'source': 'mykoweb'}, 'year': 2020}, None),
    ({'journal': 'Journal of Fungi', 'year': 2020}, None),
])
def test_group_of(row: Dict[str, Any], group: Optional[str]) -> None:
    assert group_of({'_id': 'x', **row}) == group


def test_candidates_by_group() -> None:
    rows = [{'_id': 'b', 'journal': 'Sydowia'},
            {'_id': 'a', 'journal': 'Sydowia'},
            {'_id': 'c', 'journal': 'Journal of Fungi'}]
    found = candidates_by_group(rows)
    assert list(found) == list(GROUPS)
    assert found['sydowia'] == ['a', 'b']
    assert found['jmycology'] == []


def test_draw_order_is_a_repeatable_shuffle() -> None:
    ids = [f'id{i:02d}' for i in range(20)]
    order = draw_order(ids, 7, 'sydowia')
    assert sorted(order) == ids
    assert order == draw_order(list(reversed(ids)), 7, 'sydowia')
    assert order != draw_order(ids, 7, 'jmycology')
    assert order != draw_order(ids, 8, 'sydowia')


# --- pages and labels ---------------------------------------------------

def test_split_pages() -> None:
    text = ('front matter\n--- PDF Page 1 Label i ---\nA\nmore\n\n'
            '--- PDF Page 2 Label ii ---\nB\n')
    assert split_pages(text) == {1: 'A\nmore', 2: 'B'}


def test_taxonomic_pages() -> None:
    assert taxonomic_pages(ann_for(5, [2, 4])) == {
        2: len('text of page 2'), 4: len('text of page 4')}


def test_taxonomic_pages_counts_both_labels_and_follows_markers() -> None:
    """A marker inside a labelled span moves the rest to the next page."""
    ann = ('[@--- PDF Page 1 Label 1 ---#Page-header*]\n'
           '[@Boletus edulis Bull.#Nomenclature*]\n'
           '[@Cap brown\n--- PDF Page 2 Label 2 ---\nStipe white'
           '#Description*]\n')
    assert taxonomic_pages(ann) == {
        1: len('Boletus edulis Bull.') + len('Cap brown\n'),
        2: len('\nStipe white')}


# --- the text-layer fallback (operator, 2026-12-06) ---------------------
# Persoonia (naturalis) and the Internet Archive Cryptogamie issues have
# no v4 annotation, so their windows were uniformly random: 4 of 10 in
# the second draw held plates, methods or references.  The PDFs carry a
# text layer, though, and taxonomic pages are easy to spot in it.

TAXONOMIC_PAGE = (
    'Inocybe borealis Smith, sp. nov.\n'
    'Pileus 2-4 cm latus, conicus. Lamellae adnatae.\n'
    'Stipe 3-5 cm, white. Spores 8-10 x 5-6 µm, smooth.\n'
    'Basidia 4-spored. Cheilocystidia fusiform.\n'
    'Holotype: ICELAND, Akureyri, 3 Aug. 1980, Smith 12 (L).')
METHODS_PAGE = ('Cultures were grown on malt agar at 20 °C and the\n'
                'polysaccharides measured after one month.')
# A reference list naming a new species once: one marker, a weak page.
REFERENCES_PAGE = ('NAWAWI, A. (1982). Phalangispora constricta gen. et\n'
                   'sp. nov. In Trans. Br. mycol. Soc. 79: 65-68.')


def text_pdf(texts: List[str], scanned: bool = False) -> bytes:
    """One page per text, the text in the page's text layer.
    ``scanned``: each page also a page-sized 150 DPI image, the text
    invisible behind it, as on an OCRed scan."""
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csGRAY,
                         pymupdf.IRect(0, 0, WIDTH_150_DPI, 1650), False)
    pix.clear_with(200)
    for text in texts:
        page = doc.new_page(width=612, height=792)
        if scanned:
            page.insert_image(page.rect, pixmap=pix)
        page.insert_text((72, 72), text, fontsize=9,
                         render_mode=3 if scanned else 0)
    data: bytes = doc.tobytes()
    return data


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_text_layer_weights_finds_the_taxonomic_page() -> None:
    weights = text_layer_weights(text_pdf(
        [METHODS_PAGE, TAXONOMIC_PAGE, METHODS_PAGE]))
    assert list(weights) == [2]
    assert weights[2] >= 5


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_text_layer_weights_drops_weak_pages() -> None:
    """A reference to a new species is not a treatment."""
    weights = text_layer_weights(text_pdf(
        [REFERENCES_PAGE, METHODS_PAGE, TAXONOMIC_PAGE]))
    assert list(weights) == [3]


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_text_layer_weights_without_markers_is_empty() -> None:
    """A reference page alone is still too weak: random window."""
    assert text_layer_weights(text_pdf(
        [METHODS_PAGE, REFERENCES_PAGE, METHODS_PAGE])) == {}


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_text_layer_weights_reads_an_ocred_scan() -> None:
    weights = text_layer_weights(text_pdf(
        [METHODS_PAGE, TAXONOMIC_PAGE], scanned=True))
    assert list(weights) == [2]


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
@pytest.mark.parametrize('page', [
    # French (Cryptogamie, Revue de Mycologie).
    'Chapeau 3-5 cm. Lames serrées.\nSpores 7-9 x 4-5 µm.\n'
    'Matériel étudié: FRANCE, Var, 12 oct. 1975. Holotype (PC).',
    # Latin diagnosis.
    'Pileo 2-4 cm lato, lamellis adnatis, sporis 8-10 x 5 µm.\n'
    'Typus: Herb. L 123. Species nova.',
    # German (Sydowia).
    'Hut 3-5 cm. Lamellen weiss. Sporen 8-10 x 5 µm.\n'
    'Untersuchte Kollektionen: Wien, 1950. Typus: W.',
    # Ascomycete / anamorph description in English.
    'Tricornispora bambusae, gen. et sp. nov.\n'
    'Conidiomata pycnidial. Conidia 3-armed, 20-30 x 3 µm.\n'
    'Specimens examined: Holotype UC 405186.',
])
def test_text_layer_weights_languages(page: str) -> None:
    assert list(text_layer_weights(text_pdf([METHODS_PAGE, page]))) == [2]


@pytest.mark.parametrize('weights, n_pages, starts', [
    ({7: 10}, 20, {4, 5, 6, 7}),
    ({1: 3}, 20, {1}),
    ({20: 3}, 20, {17}),
    ({}, 6, {1, 2, 3}),
    ({}, 4, {1}),
])
def test_choose_window(weights: Dict[int, int], n_pages: int,
                       starts: set) -> None:
    chosen = {choose_window(weights, n_pages, 4, random.Random(seed))
              for seed in range(200)}
    assert chosen == starts


def test_choose_window_too_short() -> None:
    with pytest.raises(ValueError):
        choose_window({}, 3, 4, random.Random(1))


# --- scan checks and excerpts -------------------------------------------

def test_a_scan_at_150_dpi() -> None:
    check = check_scan(scan_pdf(6), 2, 4)
    assert (check.pages, check.image_pages) == (4, 4)
    assert check.dpi == pytest.approx(150, abs=1)
    assert check.is_scan


def test_a_digital_pdf_is_not_a_scan() -> None:
    """A small logo image does not make a page a scan."""
    check = check_scan(digital_pdf(4), 1, 4)
    assert check == ScanCheck(4, 0, None)
    assert not check.is_scan


def test_one_digital_page_in_the_window_fails() -> None:
    check = check_scan(scan_pdf(4, digital=[3]), 1, 4)
    assert check.image_pages == 3
    assert not check.is_scan


def test_low_resolution_is_measured() -> None:
    assert check_scan(scan_pdf(4, WIDTH_40_DPI), 1, 4).dpi == (
        pytest.approx(40, abs=1))


def test_a_layered_page_is_measured_by_its_sharpest_layer() -> None:
    """Internet Archive's PDFs (archive-pdf-tools) store a page as a
    low-resolution background plus a full-resolution layer, both the
    size of the page: Cryptogamie Mycologie 6(4), 2026-12-06, has
    291 px and 874 px layers on one page, 49 and 146 DPI.  The scan's
    resolution is the sharper layer's."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for width_px in (WIDTH_40_DPI, WIDTH_150_DPI):
        pix = pymupdf.Pixmap(
            pymupdf.csGRAY,
            pymupdf.IRect(0, 0, width_px, round(width_px * 792 / 612)),
            False)
        pix.clear_with(200)
        page.insert_image(page.rect, pixmap=pix)
    check = check_scan(doc.tobytes(), 1, 1)
    assert check.is_scan
    assert check.dpi == pytest.approx(150, abs=1)


def test_the_lowest_page_resolution_counts() -> None:
    doc = pymupdf.open(stream=scan_pdf(2), filetype='pdf')
    doc.insert_pdf(pymupdf.open(stream=scan_pdf(2, WIDTH_40_DPI),
                                filetype='pdf'))
    assert check_scan(doc.tobytes(), 1, 4).dpi == pytest.approx(40, abs=1)


def test_excerpt_keeps_the_pages_and_their_images() -> None:
    excerpt = excerpt_pdf(digital_pdf(10), 3, 4)
    assert page_texts(excerpt) == [f'text of page {n}' for n in (3, 4, 5, 6)]
    assert check_scan(excerpt_pdf(scan_pdf(10), 3, 4), 1, 4).dpi == (
        pytest.approx(150, abs=1))


def test_render_pages(tmp_path: Path) -> None:
    paths = render_pages(excerpt_pdf(scan_pdf(10), 3, 4), tmp_path, 3)
    assert [p.name for p in paths] == [
        'page-003.png', 'page-004.png', 'page-005.png', 'page-006.png']
    # Pixels, not the PNG opened as a document (which reports points).
    assert pymupdf.Pixmap(str(paths[0])).width == pytest.approx(
        8.5 * 200, abs=2)


# --- select and main ----------------------------------------------------

class FakeCouch:
    """``docs``: id -> {'fields': {...}, 'attachments': {name: bytes},
    'ann': optional str}.  The annotation DB serves only ``ann``."""

    def __init__(self, docs: Dict[str, Dict[str, Any]]) -> None:
        self.docs = docs

    def get_json(self, path: str) -> Any:
        doc_id = path.strip('/').split('/', 1)[1]
        doc = self.docs[doc_id]
        return {'_id': doc_id, **doc['fields'],
                '_attachments': {n: {'length': len(b)}
                                 for n, b in doc['attachments'].items()}}

    def post_json(self, path: str, body: Any) -> Any:
        return {'docs': [{'_id': i, **d['fields']}
                         for i, d in self.docs.items()
                         if 'article.pdf' in d['attachments']]}

    def attachment(self, db: str, doc_id: str, name: str,
                   max_bytes: Optional[int] = None) -> bytes:
        doc = self.docs[doc_id]
        if db == ANN_DB:
            data = doc.get('ann')
            if data is None:
                raise urllib.error.HTTPError(
                    f'/{db}/{doc_id}/{name}', 404, 'Not Found', Message(),
                    io.BytesIO())
            return str(data).encode()
        return bytes(doc['attachments'][name])


def jm(pdf: Optional[bytes], pages: int = 12,
       ann: Optional[str] = None) -> Dict[str, Any]:
    attachments: Dict[str, bytes] = {
        'article.txt': article_txt(pages).encode()}
    if pdf is not None:
        attachments['article.pdf'] = pdf
    return {'fields': {'journal': 'The Journal of Mycology',
                       'year': 1890, 'volume': '6'},
            'attachments': attachments, 'ann': ann}


def couch() -> FakeCouch:
    return FakeCouch({
        'jm01': jm(digital_pdf(12)),
        'jm02': jm(scan_pdf(12, WIDTH_40_DPI)),
        'jm03': jm(scan_pdf(12), ann=ann_for(12, [7])),
        'jm04': jm(scan_pdf(12)),
        'jm05': jm(scan_pdf(2), pages=2),
        'jm06': jm(None),
    })


def run_select(tmp_path: Path, per_group: int = 9) -> Any:
    by_group: Dict[str, List[str]] = {g: [] for g in GROUPS}
    by_group['jmycology'] = sorted(couch().docs)
    return select(couch(), 'skol_dev', ANN_DB, by_group, tmp_path,
                  seed=3, per_group=per_group)


def test_select_skips_with_reasons(tmp_path: Path) -> None:
    entries, skipped = run_select(tmp_path)
    assert sorted(e['doc_id'] for e in entries) == ['jm03', 'jm04']
    assert {s['doc_id']: s['reason'] for s in skipped} == {
        'jm01': 'not a scan',
        'jm02': 'below 140 DPI',
        'jm05': 'fewer than 4 pages',
        'jm06': 'no article.pdf'}
    assert {s['group'] for s in skipped} == {'jmycology'}


def test_select_entry_and_files(tmp_path: Path) -> None:
    entries, _ = run_select(tmp_path)
    entry = next(e for e in entries if e['doc_id'] == 'jm03')
    first, last = entry['source_pages']
    assert first in (4, 5, 6, 7) and last == first + 3
    assert entry['stem'].startswith('scan_') and entry['scan'] is True
    assert entry['group'] == 'jmycology'
    assert entry['dpi'] == pytest.approx(150, abs=1)
    assert len(page_texts((tmp_path / entry['pdf']).read_bytes())) == 4
    baseline = (tmp_path / entry['text']).read_text()
    assert f'text of page {first}' in baseline
    assert f'text of page {last}' in baseline
    assert f'text of page {first - 1}\n' not in baseline
    pngs = sorted((tmp_path / 'pages' / entry['stem']).glob('*.png'))
    assert [p.name for p in pngs] == [f'page-{n:03d}.png'
                                      for n in range(first, last + 1)]


def test_select_stops_at_per_group(tmp_path: Path) -> None:
    entries, _ = run_select(tmp_path, per_group=1)
    assert len(entries) == 1


def select_one(tmp_path: Path, doc: Dict[str, Any]) -> Dict[str, Any]:
    """Draw one document, ``doc``, and return its manifest entry."""
    fake = FakeCouch({'only': doc})
    by_group: Dict[str, List[str]] = {g: [] for g in GROUPS}
    by_group['jmycology'] = ['only']
    entries, skipped = select(fake, 'skol_dev', ANN_DB, by_group,
                              tmp_path, seed=3, per_group=1)
    assert skipped == []
    entry: Dict[str, Any] = entries[0]
    return entry


def twelve_pages(taxonomic: int) -> List[str]:
    return [TAXONOMIC_PAGE if n == taxonomic else METHODS_PAGE
            for n in range(1, 13)]


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_select_without_annotation_reads_the_text_layer(
        tmp_path: Path) -> None:
    entry = select_one(tmp_path, jm(text_pdf(twelve_pages(10),
                                             scanned=True)))
    assert entry['source_pages'][0] in (7, 8, 9)
    assert entry['window'] == 'text layer'


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_select_prefers_the_annotation(tmp_path: Path) -> None:
    """Annotated documents are drawn as before."""
    entry = select_one(tmp_path, jm(text_pdf(twelve_pages(10),
                                             scanned=True),
                                    ann=ann_for(12, [2])))
    assert entry['source_pages'][0] in (1, 2)
    assert entry['window'] == 'annotation'


@pytest.mark.xfail(strict=True, reason='text-layer fallback not implemented yet')
def test_select_random_window_says_so(tmp_path: Path) -> None:
    entry = select_one(tmp_path, jm(scan_pdf(12)))
    assert entry['window'] == 'random'


def test_main_writes_the_set(tmp_path: Path,
                             capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / 'set'
    assert main(['--out-dir', str(out), '--seed', '3',
                 '--per-group', '2'], couch=couch()) == 0
    entries = load_manifest(out / 'manifest.json')
    assert {e.doc_id for e in entries} == {'jm03', 'jm04'}
    assert all(e.scan and e.group == 'jmycology' and e.dpi
               and e.source_pages for e in entries)
    record = json.loads((out / 'scans.json').read_text())
    assert record['seed'] == 3
    assert record['per_group'] == 2
    assert record['min_dpi'] == 140
    assert record['pages'] == 4
    assert record['ann_db'] == ANN_DB
    assert sorted(record['chosen']['jmycology']) == ['jm03', 'jm04']
    # Every other group came up short: say so.
    assert 'persoonia' in capsys.readouterr().err


def test_main_will_not_overwrite(tmp_path: Path) -> None:
    (tmp_path / 'manifest.json').write_text('{}')
    assert main(['--out-dir', str(tmp_path), '--seed', '3'],
                couch=couch()) == 1


def test_parser_is_strict(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--out-dir', str(tmp_path),
                                   '--no-such-flag'])


def test_parser_defaults(tmp_path: Path) -> None:
    args = build_parser().parse_args(['--out-dir', str(tmp_path)])
    assert (args.per_group, args.pages, args.min_dpi, args.ann_db) == (
        5, 4, 140.0, ANN_DB)
