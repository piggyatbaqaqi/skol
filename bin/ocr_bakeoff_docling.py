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
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from env_config import common_parser, get_env_config
# The manifest reader is shared with the runner.
from ocr_bakeoff_manifest import Entry, load_manifest

TESSERACT_LANGUAGES = ['eng', 'lat']


def pipeline_settings(scan: bool) -> Dict[str, Any]:
    """The Docling settings for one document, as recorded in run.json."""
    if scan:
        return {'do_ocr': True, 'ocr_engine': 'tesseract',
                'languages': list(TESSERACT_LANGUAGES),
                'force_full_page_ocr': True, 'do_table_structure': True}
    return {'do_ocr': True, 'ocr_engine': 'auto',
            'do_table_structure': True}


def build_converter(scan: bool) -> Any:
    """A Docling ``DocumentConverter`` with ``pipeline_settings(scan)``."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions, TesseractOcrOptions)
    from docling.document_converter import (
        DocumentConverter, PdfFormatOption)

    settings = pipeline_settings(scan)
    options = PdfPipelineOptions()
    options.do_ocr = settings['do_ocr']
    options.do_table_structure = settings['do_table_structure']
    if settings['ocr_engine'] == 'tesseract':
        options.ocr_options = TesseractOcrOptions(
            lang=settings['languages'],
            force_full_page_ocr=settings['force_full_page_ocr'])
    return DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def convert_all(entries: List[Entry], out_dir: Path,
                make_converter: Callable[[bool], Any] = build_converter,
                ) -> Dict[str, Dict[str, Any]]:
    """Convert every entry's PDF into ``out_dir``.

    Returns, per stem, ``pages`` and ``seconds``, or ``error`` (the
    exception's text) for a document Docling failed on; one failure does
    not stop the rest.  Converters are built once per ``scan`` value.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    converters: Dict[bool, Any] = {}
    results: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        if entry.scan not in converters:
            converters[entry.scan] = make_converter(entry.scan)
        started = time.time()
        try:
            document = converters[entry.scan].convert(entry.pdf).document
            (out_dir / f'{entry.stem}.md').write_text(
                document.export_to_markdown(), encoding='utf-8')
            (out_dir / f'{entry.stem}.docling.json').write_text(
                json.dumps(document.export_to_dict()), encoding='utf-8')
        except Exception as exc:  # one bad PDF must not stop the run
            results[entry.stem] = {'error': str(exc)}
            print(f'{entry.stem}: FAILED {exc}', flush=True)
            continue
        seconds = time.time() - started
        results[entry.stem] = {'pages': len(document.pages),
                               'seconds': round(seconds, 2)}
        print(f'{entry.stem}: {results[entry.stem]}', flush=True)
    return results


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Convert an OCR bake-off manifest with Docling '
                    '(Trello JnXFTlbK).')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Convert the manifest's documents and write ``timings.json``;
    0 unless every document failed."""
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    entries = load_manifest(args.manifest)
    results = convert_all(entries, args.out_dir, build_converter)
    (args.out_dir / 'timings.json').write_text(
        json.dumps(results, indent=1), encoding='utf-8')
    failed = [stem for stem, r in results.items() if 'error' in r]
    return 1 if entries and len(failed) == len(entries) else 0


if __name__ == '__main__':
    raise SystemExit(main())
