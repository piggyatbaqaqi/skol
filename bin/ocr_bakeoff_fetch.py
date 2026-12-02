#!/usr/bin/env python3
"""
Fetch an OCR bake-off document set from the ingest CouchDB.

Trello JnXFTlbK.  Builds what ``bin/ocr_bakeoff_run.py`` reads: for each
document ``pdfs/<stem>.pdf``, ``pdfs/<stem>.xml`` (TaxPub only; the
scorer's ground truth) and ``baseline/<stem>.txt`` (today's
``article.txt``), and ``manifest.json`` listing them.  ``fetch.json``
records how the set was drawn: database, seed, candidate count, the
documents chosen and when.

Two kinds of document:

* ``--taxpub N``: N documents drawn at random (``--seed``; one is
  chosen and recorded when not given) from those with ``article.pdf``,
  ``article.xml`` and ``article.txt``, keeping only those whose XML is
  TaxPub by ``ingestors.xml_formats.detect``.  The stored
  ``xml_format`` and ``is_taxpub`` fields are not trusted: on
  2026-12-02, 1,062 TaxPub documents were stored as ``jats``
  (docs/couchdbs.md).
* ``--scan DOC_ID ...``: named documents, marked ``scan: true``.  Their
  XML, if any, is not fetched (in skol_dev it is Internet Archive
  DjVuXML, a scan's OCR layer, not ground truth), so they are run but
  not scored.

CouchDB settings come from the ingest configuration (``--ingest-url``,
``--ingest-username``, ``--ingest-password``, ``--ingest-db-name``,
then ``INGEST_*`` / ``COUCHDB_*``).  Production is reached through an
ssh tunnel to plain HTTP (``ssh -N -L 5984:localhost:5984 skol``), so
pass ``--ingest-url http://localhost:5984``.

An existing ``manifest.json`` in ``--out-dir`` is never overwritten.

Usage::

    PYTHONPATH=.:bin python bin/ocr_bakeoff_fetch.py \\
        --out-dir /data/skol/ocr-bakeoff/smoke \\
        --ingest-url http://localhost:5984 \\
        --taxpub 5 --seed 20261202 \\
        --scan c1d6f9acf934585994e0a195f3346b7a \\
               ca712777dbb556ff9c059b57d26a0c51 \\
               2648489c68a157fbb299611badc3fdca
"""

import argparse
import base64
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from env_config import common_parser, get_env_config
from ocr_bakeoff_manifest import VERSION, load_manifest

PDF = 'article.pdf'
XML = 'article.xml'
TEXT = 'article.txt'
# Enough of the XML for ingestors.xml_formats.detect.
HEADER_BYTES = 2000

# An XML header in, its format name (or None) out.
Detect = Callable[[bytes], Optional[str]]
TAXPUB = 'taxpub'  # ingestors.xml_formats.TAXPUB
TIMEOUT_SECONDS = 600


class Couch:
    """A minimal CouchDB reader: JSON GET and POST, attachment bytes.

    ``urlopen`` replaces ``urllib.request.urlopen``, for tests.
    """

    def __init__(self, url: str, username: str, password: str,
                 urlopen: Optional[Callable[..., Any]] = None) -> None:
        self.url = url.rstrip('/')
        token = base64.b64encode(f'{username}:{password}'.encode()).decode()
        self._headers = {'Authorization': f'Basic {token}'}
        self._urlopen = urlopen or urllib.request.urlopen

    def _request(self, path: str, data: Optional[bytes] = None,
                 headers: Optional[Dict[str, str]] = None
                 ) -> urllib.request.Request:
        return urllib.request.Request(
            self.url + path, data=data,
            headers={**self._headers, **(headers or {})},
            method='GET' if data is None else 'POST')

    def get_json(self, path: str) -> Any:
        """GET ``path`` (already escaped) and parse the JSON reply."""
        with self._urlopen(self._request(path),
                           timeout=TIMEOUT_SECONDS) as reply:
            return json.load(reply)

    def post_json(self, path: str, body: Any) -> Any:
        """POST ``body`` as JSON to ``path`` and parse the reply."""
        request = self._request(path, json.dumps(body).encode(),
                                {'Content-Type': 'application/json'})
        with self._urlopen(request, timeout=TIMEOUT_SECONDS) as reply:
            return json.load(reply)

    def attachment(self, db: str, doc_id: str, name: str,
                   max_bytes: Optional[int] = None) -> bytes:
        """An attachment's bytes, or only its first ``max_bytes``."""
        path = '/' + '/'.join(urllib.parse.quote(part, safe='')
                              for part in (db, doc_id, name))
        with self._urlopen(self._request(path),
                           timeout=TIMEOUT_SECONDS) as reply:
            # CouchDB ignores Range on attachments, so stop reading.
            data: bytes = (reply.read() if max_bytes is None
                           else reply.read(max_bytes))
            return data


def taxpub_candidates(couch: Couch, db: str) -> List[str]:
    """Sorted ids of documents with ``article.pdf``, ``article.xml`` and
    ``article.txt``."""
    # Mango reads a dot as a path separator, so the names' dots are
    # escaped.
    selector = {'_attachments.' + name.replace('.', '\\.'):
                {'$exists': True} for name in (PDF, XML, TEXT)}
    reply = couch.post_json(f'/{urllib.parse.quote(db, safe="")}/_find',
                            {'selector': selector, 'fields': ['_id'],
                             'limit': 1_000_000})
    return sorted(row['_id'] for row in reply['docs'])


def draw_taxpub(couch: Couch, db: str, candidates: List[str], n: int,
                seed: int, detect: Optional[Detect] = None) -> List[str]:
    """``n`` candidates whose XML is TaxPub, in the order a
    ``random.Random(seed)`` shuffle of ``candidates`` reaches them.
    Raises ValueError when fewer than ``n`` are TaxPub.  ``detect``
    defaults to ``ingestors.xml_formats.detect``."""
    if detect is None:
        from ingestors.xml_formats import detect as detect_format
        detect = detect_format
    order = list(candidates)
    random.Random(seed).shuffle(order)
    chosen: List[str] = []
    for doc_id in order:
        if len(chosen) == n:
            break
        header = couch.attachment(db, doc_id, XML, max_bytes=HEADER_BYTES)
        if detect(header) == TAXPUB:
            chosen.append(doc_id)
    if len(chosen) < n:
        raise ValueError(f'only {len(chosen)} of {len(candidates)} '
                         f'candidates are TaxPub; {n} wanted')
    return chosen


def slug(text: str) -> str:
    """Lower-case letters and digits only."""
    return re.sub(r'[^a-z0-9]', '', text.lower())


def stem_for(doc: Dict[str, Any], kind: str) -> str:
    """``<kind>_<journal>[_v<volume>][_<year>]_<first 8 of the id>``,
    each part slugged; ``doc`` when there is no journal."""
    parts = [kind, slug(str(doc.get('journal') or '')) or 'doc']
    if doc.get('volume'):
        parts.append('v' + slug(str(doc['volume'])))
    if doc.get('year'):
        parts.append(slug(str(doc['year'])))
    parts.append(str(doc['_id'])[:8])
    return '_'.join(parts)


def fetch_document(couch: Couch, db: str, doc_id: str, out_dir: Path,
                   scan: bool) -> Dict[str, Any]:
    """Write one document's files under ``out_dir`` and return its
    manifest entry (``stem``, ``doc_id``, ``pdf``, ``scan``, and
    ``xml`` / ``text`` when written; paths relative to ``out_dir``).

    A TaxPub document gets ``pdfs/<stem>.xml``; a scan never does, and
    a document that is neither is named ``doc_...``.
    ``baseline/<stem>.txt`` is written when ``article.txt`` exists.
    Raises ValueError for a document without ``article.pdf``.
    """
    from ingestors.xml_formats import detect

    meta = couch.get_json(f'/{urllib.parse.quote(db, safe="")}/'
                          f'{urllib.parse.quote(doc_id, safe="")}')
    attachments = meta.get('_attachments', {})
    if PDF not in attachments:
        raise ValueError(f'{doc_id} has no {PDF}')
    xml: Optional[bytes] = None
    if not scan and XML in attachments:
        xml = couch.attachment(db, doc_id, XML)
        if detect(xml[:HEADER_BYTES]) != TAXPUB:
            xml = None
    kind = 'scan' if scan else 'taxpub' if xml is not None else 'doc'
    stem = stem_for(meta, kind)
    entry: Dict[str, Any] = {'stem': stem, 'doc_id': doc_id,
                             'pdf': f'pdfs/{stem}.pdf'}
    (out_dir / 'pdfs').mkdir(parents=True, exist_ok=True)
    (out_dir / entry['pdf']).write_bytes(couch.attachment(db, doc_id, PDF))
    if xml is not None:
        entry['xml'] = f'pdfs/{stem}.xml'
        (out_dir / entry['xml']).write_bytes(xml)
    if TEXT in attachments:
        entry['text'] = f'baseline/{stem}.txt'
        (out_dir / 'baseline').mkdir(parents=True, exist_ok=True)
        (out_dir / entry['text']).write_bytes(
            couch.attachment(db, doc_id, TEXT))
    entry['scan'] = scan
    return entry


def write_manifest(out_dir: Path, entries: List[Dict[str, Any]]) -> Path:
    """Write ``manifest.json`` (version 1), check it loads with
    ``ocr_bakeoff_manifest.load_manifest``, and return its path."""
    path = out_dir / 'manifest.json'
    path.write_text(json.dumps({'version': VERSION, 'documents': entries},
                               indent=1) + '\n', encoding='utf-8')
    load_manifest(path)
    return path


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Fetch an OCR bake-off document set from the ingest '
                    'CouchDB (Trello JnXFTlbK).')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--taxpub', type=int, default=0,
                        help='TaxPub documents to draw at random')
    parser.add_argument('--seed', type=int, default=None,
                        help='seed for the draw (default: chosen and '
                             'recorded in fetch.json)')
    parser.add_argument('--scan', nargs='+', default=[], metavar='DOC_ID',
                        help='scanned documents to add (not scored)')
    return parser


def main(argv: Optional[List[str]] = None,
         couch: Optional[Couch] = None) -> int:
    """Draw, fetch and write the set; 0 on success.  ``couch`` replaces
    the client built from the ingest settings, for tests."""
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    db = config.get('ingest_db_name') or 'skol_dev'
    out_dir: Path = args.out_dir
    if not args.taxpub and not args.scan:
        print('nothing to fetch: give --taxpub and/or --scan',
              file=sys.stderr)
        return 1
    if (out_dir / 'manifest.json').exists():
        print(f'{out_dir / "manifest.json"} exists; not overwriting',
              file=sys.stderr)
        return 1
    if couch is None:
        couch = Couch(config['ingest_url'], config['ingest_username'],
                      config['ingest_password'])
    seed = (args.seed if args.seed is not None
            else random.SystemRandom().randrange(2 ** 31))
    candidates: List[str] = []
    taxpub: List[str] = []
    if args.taxpub:
        candidates = taxpub_candidates(couch, db)
        taxpub = draw_taxpub(couch, db, candidates, args.taxpub, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [fetch_document(couch, db, doc_id, out_dir, scan=False)
               for doc_id in taxpub]
    entries += [fetch_document(couch, db, doc_id, out_dir, scan=True)
                for doc_id in args.scan]
    for entry in entries:
        print(f'{entry["doc_id"]} -> {entry["stem"]}', flush=True)
    record = {'database': db, 'seed': seed, 'candidates': len(candidates),
              'taxpub': taxpub, 'scan': list(args.scan),
              'fetched_at': datetime.now(timezone.utc).isoformat()}
    (out_dir / 'fetch.json').write_text(json.dumps(record, indent=1) + '\n',
                                        encoding='utf-8')
    write_manifest(out_dir, entries)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
