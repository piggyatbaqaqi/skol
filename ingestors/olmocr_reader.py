"""olmOCR results -> document model, for scans (E6-1a-3).

Reads olmOCR's results JSONL (``workspace/results/*.jsonl``), not its
Markdown: the JSONL keeps each page's character range
(``attributes.pdf_page_numbers``), each page's language
(``attributes.primary_language``) and the olmOCR version.  One results
file holds many documents; the record is chosen by the source PDF's
file name.  Decisions recorded in docs/structure_ocr.md §12
(2026-12-11):

* Each page's text splits into blocks at blank lines
  (:func:`split_blocks`).  A ``#`` line is a heading at its level, an
  HTML ``<table>`` a table, an image link a figure (its alt text), and
  ``-``, ``*``, ``+`` or ``1.`` lines list items.  A list item keeps its
  number ("5. …"); bullet characters are dropped.  Anything else is a
  paragraph.
* A block's source is its page (olmOCR gives no boxes) and its language
  the page's.  A paragraph crossing a page break stays two blocks.

Skeleton: tests in olmocr_reader_test.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ingestors.document_model import Block, Document, SourceKind
from ingestors.document_reader import ReadContext

READER_NAME = 'olmocr_reader'
READER_VERSION = '1'
ENGINE = 'olmocr'


def split_blocks(text: str, page: int,
                 language: Optional[str]) -> List[Block]:
    """The blocks of one page's text, in order, without section paths."""
    raise NotImplementedError


def find_record(output: Path, source_pdf: Path) -> Dict[str, Any]:
    """The record in the results JSONL at ``output`` whose source file
    has ``source_pdf``'s file name.

    Raises:
        ValueError: When no record, or more than one, matches.
    """
    raise NotImplementedError


class OlmocrReader:
    """Reads one document from olmOCR's results JSONL."""

    name: str = READER_NAME
    version: str = READER_VERSION
    source_kind: SourceKind = SourceKind.SCAN

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document model for ``context.source_pdf`` in the results
        file at ``output``."""
        raise NotImplementedError
