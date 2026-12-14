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
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ingestors.document_model import (
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
    assign_section_paths,
)
from ingestors.document_reader import ReadContext

READER_NAME = 'olmocr_reader'
READER_VERSION = '1'
ENGINE = 'olmocr'

_BLANK_LINES = re.compile(r'\n[ \t]*\n')
_HEADING = re.compile(r'(#+)[ \t]+(.*)')
_FIGURE = re.compile(r'!\[(.*)\]\([^)]*\)')
_NUMBERED = re.compile(r'\d+[.)][ \t]')
_BULLET = re.compile(r'[-*+][ \t]+')

_Piece = Tuple[BlockKind, str, Optional[int]]


def _list_items(lines: List[str]) -> List[str]:
    """The items of a chunk whose first line has a list marker.  A
    numbered item keeps its number; a bullet is dropped; an unmarked
    line continues the item before it."""
    items: List[str] = []
    for line in lines:
        bullet = _BULLET.match(line)
        if bullet:
            items.append(line[bullet.end():])
        elif _NUMBERED.match(line):
            items.append(line)
        else:
            items[-1] += '\n' + line
    return items


def _is_list_item(line: str) -> bool:
    return bool(_BULLET.match(line) or _NUMBERED.match(line))


def _chunk_blocks(chunk: str) -> List[_Piece]:
    """The (kind, text, level) of each block in one chunk between blank
    lines."""
    lines = chunk.split('\n')
    heading = _HEADING.fullmatch(lines[0])
    if heading:
        rest = '\n'.join(lines[1:]).strip()
        return ([(BlockKind.HEADING, heading.group(2).strip(),
                  len(heading.group(1)))]
                + (_chunk_blocks(rest) if rest else []))
    if chunk.startswith('<table'):
        return [(BlockKind.TABLE, chunk, None)]
    figure = _FIGURE.fullmatch(chunk)
    if figure:
        return [(BlockKind.FIGURE, figure.group(1), None)]
    if _is_list_item(lines[0]):
        return [(BlockKind.LIST_ITEM, item, None)
                for item in _list_items(lines)]
    return [(BlockKind.PARAGRAPH, chunk, None)]


def split_blocks(text: str, page: int,
                 language: Optional[str]) -> List[Block]:
    """The blocks of one page's text, in order, without section paths."""
    source = SourceSpan(pages=(page,))
    blocks: List[Block] = []
    for chunk in _BLANK_LINES.split(text):
        chunk = chunk.strip()
        if not chunk:
            continue
        for kind, block_text, level in _chunk_blocks(chunk):
            blocks.append(Block(kind=kind, text=block_text, source=source,
                                level=level, language=language))
    return blocks


def find_record(output: Path, source_pdf: Path) -> Dict[str, Any]:
    """The record in the results JSONL at ``output`` whose source file
    has ``source_pdf``'s file name.

    Raises:
        ValueError: When no record, or more than one, matches.
    """
    matches: List[Dict[str, Any]] = []
    with output.open(encoding='utf-8') as lines:
        for line in lines:
            if not line.strip():
                continue
            record: Dict[str, Any] = json.loads(line)
            source = record.get('metadata', {}).get('Source-File', '')
            if Path(source).name == source_pdf.name:
                matches.append(record)
    if len(matches) != 1:
        found = 'no record' if not matches else f'{len(matches)} records'
        raise ValueError(
            f'{found} for {source_pdf.name} in {output}; expected one')
    return matches[0]


class OlmocrReader:
    """Reads one document from olmOCR's results JSONL."""

    name: str = READER_NAME
    version: str = READER_VERSION
    source_kind: SourceKind = SourceKind.SCAN

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document model for ``context.source_pdf`` in the results
        file at ``output``."""
        if context.source_pdf is None:
            raise ValueError(f'{context.doc_id}: olmOCR results are matched '
                             'by the source_pdf file name; none was given')
        record = find_record(output, context.source_pdf)
        text: str = record['text']
        attributes = record['attributes']
        page_languages: List[Optional[str]] = list(
            attributes.get('primary_language') or [])
        blocks: List[Block] = []
        languages: List[str] = []
        for index, (start, end, page) in enumerate(
                attributes['pdf_page_numbers']):
            language = (page_languages[index]
                        if index < len(page_languages) else None)
            page_blocks = split_blocks(text[start:end], page, language)
            if language and page_blocks and language not in languages:
                languages.append(language)
            blocks.extend(page_blocks)
        return Document(
            doc_id=context.doc_id,
            blocks=assign_section_paths(blocks),
            provenance=Provenance(
                source_kind=self.source_kind,
                engine=ENGINE,
                engine_version=str(record['metadata']['olmocr-version']),
                reader=self.name,
                reader_version=self.version,
                recorded_at=context.recorded_at,
                languages=tuple(languages),
                min_ppi=context.min_ppi,
                text_layer_discarded=True,
            ),
        )
