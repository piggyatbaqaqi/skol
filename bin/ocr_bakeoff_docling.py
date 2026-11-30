#!/usr/bin/env python3
"""
Convert the PDFs of an OCR bake-off manifest with Docling.

Runs inside the ``docling3.14`` conda env (Trello JnXFTlbK); the
bake-off runner, ``bin/ocr_bakeoff_run.py``, starts it there.  For each
document it writes ``<stem>.md`` (the markdown the scorer reads) and
``<stem>.docling.json`` (Docling's native document, which keeps the page
and bounding box of every item), and it writes ``timings.json`` with the
pages and seconds per document.

Settings: OCR on, with Docling's automatic engine choice (RapidOCR on
this machine) and table structure on.  A document the manifest marks as
a scan is OCRed in full with Tesseract (``eng`` + ``lat``), so its old
text layer is ignored.

Docling is imported only when a converter is built, so the module can be
imported (and tested) without it.

Usage (normally via the runner)::

    PYTHONPATH=bin conda run -n docling3.14 python \\
        bin/ocr_bakeoff_docling.py --manifest m.json --out-dir runs/docling
"""

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# The manifest reader is shared with the runner.
from ocr_bakeoff_manifest import Entry

TESSERACT_LANGUAGES = ['eng', 'lat']


def pipeline_settings(scan: bool) -> Dict[str, Any]:
    """The Docling settings for one document, as recorded in run.json."""
    raise NotImplementedError


def build_converter(scan: bool) -> Any:
    """A Docling ``DocumentConverter`` with ``pipeline_settings(scan)``."""
    raise NotImplementedError


def convert_all(entries: List[Entry], out_dir: Path,
                make_converter: Callable[[bool], Any] = build_converter,
                ) -> Dict[str, Dict[str, Any]]:
    """Convert every entry's PDF into ``out_dir``.

    Returns, per stem, ``pages`` and ``seconds``, or ``error`` (the
    exception's text) for a document Docling failed on; one failure does
    not stop the rest.  Converters are built once per ``scan`` value.
    """
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None) -> int:
    """Convert the manifest's documents and write ``timings.json``;
    0 unless every document failed."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
