"""Docling document -> document model, for born-digital PDFs (E6-1a-3).

Reads a ``<stem>.docling.json`` through docling-core's API, never by
walking the JSON (docs/structure_ocr.md §6, 2026-11-30).  Decisions
recorded in §12 (2026-12-11):

* Items are read in Docling's reading order, running heads and page
  footers (Docling's furniture layer) included.  The layout filter
  (E6-2) drops them.
* Each Docling label maps to a block kind (:func:`block_kind_for`).
  Labels with no kind of their own become paragraphs carrying a
  ``layout`` assertion whose value is the Docling label, from
  ``ocr-layout``.
* Table text is HTML, so cells spanning rows or columns survive.
* A list item keeps its number ("5. …"); bullet characters are dropped.
* Boxes are in PDF points with the origin at the top left.

Skeleton: tests in docling_reader_test.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from ingestors.document_model import (
    Assertion,
    BlockKind,
    Document,
    SourceKind,
)
from ingestors.document_reader import ReadContext

READER_NAME = 'docling_reader'
READER_VERSION = '1'
ENGINE = 'docling'
LAYOUT_ORIGIN = 'ocr-layout'


def block_kind_for(label: str) -> Tuple[BlockKind, Optional[Assertion]]:
    """The block kind for a Docling item label, and the ``layout``
    assertion to attach when the kind doesn't say what the item is."""
    raise NotImplementedError


class DoclingReader:
    """Reads a Docling document saved as JSON."""

    name: str = READER_NAME
    version: str = READER_VERSION
    source_kind: SourceKind = SourceKind.BORN_DIGITAL

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document model for the Docling JSON at ``output``.

        Raises:
            ValueError: When ``context.engine_version`` is missing:
                Docling's JSON doesn't record which Docling wrote it.
        """
        raise NotImplementedError
