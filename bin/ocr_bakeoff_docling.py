#!/usr/bin/env python3
"""
Convert the PDFs of an OCR bake-off manifest with Docling.

Runs inside the ``docling3.14`` conda env (Trello JnXFTlbK); the
bake-off runner, ``bin/ocr_bakeoff_run.py``, starts it there.  For each
document it writes ``<stem>.md`` (the markdown the scorer reads) and
``<stem>.docling.json`` (Docling's native document, which keeps the page
and bounding box of every item) and the figure crops with their index
(``<stem>.figures/``, ``<stem>.figures.json``; see
``ocr_bakeoff_figures``), and it writes ``timings.json`` with the pages
and seconds per document.

Settings: OCR on, with Docling's automatic engine choice (RapidOCR on
this machine), table structure on, and picture images at 144 DPI.  A
document the manifest marks as a scan is OCRed in full with Tesseract
(``eng``, ``lat``, ``fra`` and ``deu``, or the manifest entry's
``languages``), so its old text layer is ignored.

``--vram-limit-gib`` caps PyTorch's share of the GPU (see
``vram_limit``); the runner passes it on.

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
from typing import Any, Callable, Dict, List, Optional, Tuple

from env_config import common_parser, get_env_config
# The manifest reader is shared with the runner.
from ocr_bakeoff_figures import docling_figures, write_figures
from ocr_bakeoff_manifest import Entry, load_manifest
from vram_limit import limit_torch_vram

# Sydowia and Annales Mycologici are largely German and French.
TESSERACT_LANGUAGES = ['eng', 'lat', 'fra', 'deu']
# Figure crops at 144 DPI (Docling renders pages at 72 DPI x scale).
IMAGES_SCALE = 2.0


def pipeline_settings(scan: bool,
                      languages: Optional[Tuple[str, ...]] = None,
                      ) -> Dict[str, Any]:
    """The Docling settings for one document, as recorded in run.json.
    A scan's Tesseract uses ``languages``, default TESSERACT_LANGUAGES;
    a digital PDF ignores them (RapidOCR reads only the regions without
    a text layer)."""
    figures = {'generate_picture_images': True,
               'images_scale': IMAGES_SCALE}
    if scan:
        return {'do_ocr': True, 'ocr_engine': 'tesseract',
                'languages': list(languages or TESSERACT_LANGUAGES),
                'force_full_page_ocr': True, 'do_table_structure': True,
                **figures}
    return {'do_ocr': True, 'ocr_engine': 'auto',
            'do_table_structure': True, **figures}


def build_converter(scan: bool,
                    languages: Optional[Tuple[str, ...]] = None) -> Any:
    """A Docling ``DocumentConverter`` with
    ``pipeline_settings(scan, languages)``."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions, TesseractOcrOptions)
    from docling.document_converter import (
        DocumentConverter, PdfFormatOption)

    settings = pipeline_settings(scan, languages)
    options = PdfPipelineOptions()
    options.do_ocr = settings['do_ocr']
    options.do_table_structure = settings['do_table_structure']
    options.generate_picture_images = settings['generate_picture_images']
    options.images_scale = settings['images_scale']
    if settings['ocr_engine'] == 'tesseract':
        options.ocr_options = TesseractOcrOptions(
            lang=settings['languages'],
            force_full_page_ocr=settings['force_full_page_ocr'])
    return DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def convert_all(entries: List[Entry], out_dir: Path,
                make_converter: Callable[..., Any] = build_converter,
                ) -> Dict[str, Dict[str, Any]]:
    """Convert every entry's PDF into ``out_dir``.

    Returns, per stem, ``pages`` and ``seconds``, or ``error`` (the
    exception's text) for a document Docling failed on; one failure does
    not stop the rest.  ``make_converter(scan, languages)`` is called
    once per ``scan`` value and, for scans, per ``languages``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    converters: Dict[Tuple[bool, Optional[Tuple[str, ...]]], Any] = {}
    results: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        key = (entry.scan, entry.languages if entry.scan else None)
        if key not in converters:
            converters[key] = make_converter(*key)
        started = time.time()
        try:
            document = converters[key].convert(entry.pdf).document
            (out_dir / f'{entry.stem}.md').write_text(
                document.export_to_markdown(), encoding='utf-8')
            (out_dir / f'{entry.stem}.docling.json').write_text(
                json.dumps(document.export_to_dict()), encoding='utf-8')
            write_figures(entry.stem, out_dir, docling_figures(document))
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
    parser.add_argument('--vram-limit-gib', type=float, default=None,
                        help="cap PyTorch's VRAM at this many GiB "
                             '(default no cap)')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Convert the manifest's documents and write ``timings.json``;
    0 unless every document failed.  ``--vram-limit-gib`` is set before
    Docling loads a model."""
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    entries = load_manifest(args.manifest)
    if args.vram_limit_gib:
        limit_torch_vram(args.vram_limit_gib)
    results = convert_all(entries, args.out_dir, build_converter)
    (args.out_dir / 'timings.json').write_text(
        json.dumps(results, indent=1), encoding='utf-8')
    failed = [stem for stem, r in results.items() if 'error' in r]
    return 1 if entries and len(failed) == len(entries) else 0


if __name__ == '__main__':
    raise SystemExit(main())
