#!/usr/bin/env python3
"""
Convert the PDFs of an OCR bake-off manifest with Granite Docling V2.

Runs inside the ``docling3.14`` conda env (Trello JnXFTlbK), which has
Transformers >= 5.23, docling-core's DocLang reader and pypdfium2.  Each
page is rendered at 144 DPI and sent alone to the model with the prompt
``<doclang>``, decoding greedily (``do_sample=False``), so a rerun gives
the same output.  The pages' DocLang is read into one DoclingDocument.

For each document it writes ``<stem>.md`` (the markdown the scorer
reads), ``<stem>.doclang.json`` (the raw DocLang, one string per page),
``<stem>.docling.json``, and the figure crops with their index (see
``ocr_bakeoff_figures``); and ``timings.json`` with pages and seconds per
document.  Scans are treated like any other PDF: the model reads the
page image either way.

The model defaults to ``ibm-granite/granite-docling-v2-2b`` (Apache-2.0;
5.4 GB of weights, about 5 GiB of VRAM on one page);
``ibm-granite/granite-docling-v2-500m`` is the smaller sibling.  The
``-mlx`` builds are for Apple silicon and do not run here.

Torch, Transformers, docling-core and pypdfium2 are imported only when
used, so the module can be imported (and tested) without them.

Usage (normally via the runner)::

    PYTHONPATH=.:bin conda run -n docling3.14 python \\
        bin/ocr_bakeoff_granite.py --manifest m.json --out-dir runs/granite
"""

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ocr_bakeoff_figures import Figure
from ocr_bakeoff_manifest import Entry

DEFAULT_MODEL = 'ibm-granite/granite-docling-v2-2b'
MODELS = (DEFAULT_MODEL, 'ibm-granite/granite-docling-v2-500m')
DPI = 144
PROMPT = '<doclang>'
MAX_NEW_TOKENS = 16384

# A page image in, the model's DocLang out.
Generate = Callable[[Any], str]


def granite_settings(model: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """The settings recorded in run.json."""
    raise NotImplementedError


def render_pages(pdf: Path, dpi: int = DPI) -> List[Any]:
    """Every page of ``pdf`` as an RGB PIL image."""
    raise NotImplementedError


def build_generator(model: str = DEFAULT_MODEL) -> Generate:
    """Load ``model`` on the GPU; return a greedy page -> DocLang function."""
    raise NotImplementedError


def deserialize(doclangs: List[str]) -> Any:
    """One DoclingDocument from per-page DocLang (page i is page_no i+1)."""
    raise NotImplementedError


def granite_figures(document: Any, page_images: List[Any]) -> List[Figure]:
    """Crop each picture of ``document`` out of its page image."""
    raise NotImplementedError


def convert_all(entries: List[Entry], out_dir: Path, generate: Generate,
                render: Callable[[Path], List[Any]] = render_pages,
                read: Callable[[List[str]], Any] = deserialize,
                ) -> Dict[str, Dict[str, Any]]:
    """Convert every entry into ``out_dir``; per stem ``pages`` and
    ``seconds``, or ``error`` -- one failure does not stop the rest."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None) -> int:
    """Convert the manifest and write ``timings.json``; 0 unless every
    document failed."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
