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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PDF = 'article.pdf'
XML = 'article.xml'
TEXT = 'article.txt'
# Enough of the XML for ingestors.xml_formats.detect.
HEADER_BYTES = 2000

# An XML header in, its format name (or None) out.
Detect = Callable[[bytes], Optional[str]]


class Couch:
    """A minimal CouchDB reader: JSON GET and POST, attachment bytes.

    ``urlopen`` replaces ``urllib.request.urlopen``, for tests.
    """

    def __init__(self, url: str, username: str, password: str,
                 urlopen: Optional[Callable[..., Any]] = None) -> None:
        raise NotImplementedError

    def get_json(self, path: str) -> Any:
        """GET ``path`` (already escaped) and parse the JSON reply."""
        raise NotImplementedError

    def post_json(self, path: str, body: Any) -> Any:
        """POST ``body`` as JSON to ``path`` and parse the reply."""
        raise NotImplementedError

    def attachment(self, db: str, doc_id: str, name: str,
                   max_bytes: Optional[int] = None) -> bytes:
        """An attachment's bytes, or only its first ``max_bytes``."""
        raise NotImplementedError


def taxpub_candidates(couch: Couch, db: str) -> List[str]:
    """Sorted ids of documents with ``article.pdf``, ``article.xml`` and
    ``article.txt``."""
    raise NotImplementedError


def draw_taxpub(couch: Couch, db: str, candidates: List[str], n: int,
                seed: int, detect: Optional[Detect] = None) -> List[str]:
    """``n`` candidates whose XML is TaxPub, in the order a
    ``random.Random(seed)`` shuffle of ``candidates`` reaches them.
    Raises ValueError when fewer than ``n`` are TaxPub.  ``detect``
    defaults to ``ingestors.xml_formats.detect``."""
    raise NotImplementedError


def slug(text: str) -> str:
    """Lower-case letters and digits only."""
    raise NotImplementedError


def stem_for(doc: Dict[str, Any], kind: str) -> str:
    """``<kind>_<journal>[_v<volume>][_<year>]_<first 8 of the id>``,
    each part slugged; ``doc`` when there is no journal."""
    raise NotImplementedError


def fetch_document(couch: Couch, db: str, doc_id: str, out_dir: Path,
                   scan: bool) -> Dict[str, Any]:
    """Write one document's files under ``out_dir`` and return its
    manifest entry (``stem``, ``doc_id``, ``pdf``, ``scan``, and
    ``xml`` / ``text`` when written; paths relative to ``out_dir``).

    A TaxPub document gets ``pdfs/<stem>.xml``; a scan never does.
    ``baseline/<stem>.txt`` is written when ``article.txt`` exists.
    Raises ValueError for a document without ``article.pdf``.
    """
    raise NotImplementedError


def write_manifest(out_dir: Path, entries: List[Dict[str, Any]]) -> Path:
    """Write ``manifest.json`` (version 1), check it loads with
    ``ocr_bakeoff_manifest.load_manifest``, and return its path."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None,
         couch: Optional[Couch] = None) -> int:
    """Draw, fetch and write the set; 0 on success.  ``couch`` replaces
    the client built from the ingest settings, for tests."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
