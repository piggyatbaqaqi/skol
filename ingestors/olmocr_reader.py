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

Markup (operator, 2026-12-17; reader version 2): nothing olmOCR marked
is dropped.

* ``<i>``, ``<b>``, ``<sup>``, ``<sub>`` and markdown ``*x*``, ``**x**``
  and ``_x_`` leave the text and become ``italic``, ``bold``, ``sup``
  and ``sub`` spans (origin ``olmocr``), nesting kept; ``<br>`` is a
  line break.  Only balanced tags and clean pairs count: anything else
  in angle brackets or asterisks stays text, as does LaTeX math
  (Trello Vghq6fi4).
* A table keeps its structure only, as the JATS reader writes tables
  (``table``, ``thead``, ``tbody``, ``tfoot``, ``tr``, ``th``, ``td``;
  ``colspan`` and ``rowspan``), with cell typography as spans over the
  escaped cell text.  A table that does not parse cleanly (olmOCR cut
  it off) stays as olmOCR wrote it.
"""
from __future__ import annotations

import html
import html.parser
import json
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from ingestors.document_model import (
    Block,
    BlockKind,
    Document,
    InlineSpan,
    Provenance,
    SourceKind,
    SourceSpan,
    assign_section_paths,
)
from ingestors.document_reader import ReadContext

READER_NAME = 'olmocr_reader'
READER_VERSION = '2'
ENGINE = 'olmocr'

_BLANK_LINES = re.compile(r'\n[ \t]*\n')
_HEADING = re.compile(r'(#+)[ \t]+(.*)')
_FIGURE = re.compile(r'!\[(.*)\]\([^)]*\)')
_NUMBERED = re.compile(r'\d+[.)][ \t]')
_BULLET = re.compile(r'[-*+][ \t]+')

_Piece = Tuple[BlockKind, str, Optional[int]]

ORIGIN = 'olmocr'
# Inline tags and the span labels they become (the JATS reader's).
TYPOGRAPHY: Dict[str, str] = {
    'i': 'italic', 'b': 'bold', 'sup': 'sup', 'sub': 'sub'}
TABLE_TAGS: FrozenSet[str] = frozenset({
    'table', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td'})
_INLINE_TAG = re.compile(r'<(/?)(i|b|sup|sub)>|<br\s*/?>')
# Markdown emphasis: a clean pair on one line, not inside a word.
_EMPHASIS = (
    ('bold', re.compile(r'(?<![\w*])\*\*(?=[^\s*])([^*\n]+?)'
                        r'(?<=[^\s*])\*\*(?![\w*])')),
    ('italic', re.compile(r'(?<![\w*])\*(?=[^\s*])([^*\n]+?)'
                          r'(?<=[^\s*])\*(?![\w*])')),
    ('italic', re.compile(r'(?<![\w_])_(?=[^\s_])([^_\n]+?)'
                          r'(?<=[^\s_])_(?![\w_])')),
)

_Edit = Tuple[int, int, str]          # replace text[start:end] with str
_Mark = Tuple[str, int, int]          # label, inner start, inner end


def _trimmed(text: str, label: str, start: int,
             end: int) -> Optional[InlineSpan]:
    """A span over ``text[start:end]`` without its surrounding
    whitespace; None when nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return InlineSpan(start, end, label, ORIGIN) if start < end else None


def _html_marks(text: str) -> Tuple[List[_Edit], List[_Mark]]:
    """Balanced inline tags (each a removal) and ``<br>`` (a line
    break).  A closer that does not close the innermost open tag, and
    an opener never closed, stay text."""
    edits: List[_Edit] = []
    marks: List[_Mark] = []
    stack: List[Tuple[str, int, int]] = []     # name, start, end
    for match in _INLINE_TAG.finditer(text):
        name = match.group(2)
        if name is None:
            edits.append((match.start(), match.end(), '\n'))
        elif not match.group(1):
            stack.append((name, match.start(), match.end()))
        elif stack and stack[-1][0] == name:
            _name, start, end = stack.pop()
            edits.append((start, end, ''))
            edits.append((match.start(), match.end(), ''))
            marks.append((TYPOGRAPHY[name], end, match.start()))
    return edits, marks


def _emphasis_marks(text: str, taken: List[_Edit]
                    ) -> Tuple[List[_Edit], List[_Mark]]:
    """Markdown emphasis pairs that touch no other edit."""
    edits: List[_Edit] = []
    marks: List[_Mark] = []
    busy = [(start, end) for start, end, _r in taken]
    for label, pattern in _EMPHASIS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < b and a < end for a, b in busy):
                continue
            inner_start, inner_end = match.span(1)
            busy.append((start, end))
            edits.append((start, inner_start, ''))
            edits.append((inner_end, end, ''))
            marks.append((label, inner_start, inner_end))
    return edits, marks


def _apply(text: str, edits: List[_Edit], marks: List[_Mark]
           ) -> Tuple[str, Tuple[InlineSpan, ...]]:
    """``text`` with the edits made, and the marks as spans over the
    result."""
    moved: List[int] = []
    out: List[str] = []
    length, position = 0, 0
    for start, end, replacement in sorted(edits):
        for char in text[position:start]:
            moved.append(length)
            out.append(char)
            length += 1
        moved.extend([length] * (end - start))
        out.append(replacement)
        length += len(replacement)
        position = end
    for char in text[position:]:
        moved.append(length)
        out.append(char)
        length += 1
    moved.append(length)
    result = ''.join(out)
    spans = [_trimmed(result, label, moved[start], moved[end])
             for label, start, end in marks]
    return result, tuple(s for s in spans if s is not None)


def markup(text: str) -> Tuple[str, Tuple[InlineSpan, ...]]:
    """A non-table block's text without olmOCR's typography, and the
    typography as spans."""
    edits, marks = _html_marks(text)
    more_edits, more_marks = _emphasis_marks(text, edits)
    return _apply(text, edits + more_edits, marks + more_marks)


class _Unclean(Exception):
    """The table is not one clean table."""


class _TableParser(html.parser.HTMLParser):
    """Rewrites a table as structure plus cell text, collecting cell
    typography as spans."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.length = 0
        self.spans: List[InlineSpan] = []
        self.structure: List[str] = []
        self.inline: List[Tuple[str, int]] = []
        self.done = False

    def _add(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def _in_cell(self) -> bool:
        return bool(self.structure) and self.structure[-1] in ('th', 'td')

    def handle_starttag(self, tag: str,
                        attrs: List[Tuple[str, Optional[str]]]) -> None:
        if self.done:
            raise _Unclean('content after the table')
        if tag in TABLE_TAGS:
            if self.inline or (not self.structure) != (tag == 'table'):
                raise _Unclean(f'<{tag}> out of place')
            kept = ''.join(
                f' {name}="{html.escape(value or "")}"'
                for name, value in attrs
                if name in ('colspan', 'rowspan')
                and value not in (None, '', '1'))
            self.structure.append(tag)
            self._add(f'<{tag}{kept}>')
        elif tag in TYPOGRAPHY and self._in_cell():
            self.inline.append((tag, self.length))
        elif tag == 'br' and self._in_cell():
            self._add('\n')
        else:
            raise _Unclean(f'<{tag}> in a table')

    def handle_startendtag(self, tag: str,
                           attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == 'br' and self._in_cell():
            self._add('\n')
        else:
            raise _Unclean(f'<{tag}/> in a table')

    def handle_endtag(self, tag: str) -> None:
        if tag in TYPOGRAPHY:
            if not self.inline or self.inline[-1][0] != tag:
                raise _Unclean(f'</{tag}> closes nothing')
            _tag, start = self.inline.pop()
            span = _trimmed(''.join(self.parts), TYPOGRAPHY[tag], start,
                            self.length)
            if span is not None:
                self.spans.append(span)
            return
        if (tag not in TABLE_TAGS or not self.structure
                or self.structure[-1] != tag or self.inline):
            raise _Unclean(f'</{tag}> out of place')
        self.structure.pop()
        self._add(f'</{tag}>')
        if not self.structure:
            self.done = True

    def handle_data(self, data: str) -> None:
        if self._in_cell():
            self._add(html.escape(data, quote=False))
        elif data.strip():
            raise _Unclean('text outside the cells')


def table_markup(text: str) -> Tuple[str, Tuple[InlineSpan, ...]]:
    """A table's structure and cell text, with its cell typography as
    spans; the table as written, without spans, when it is not one
    clean table."""
    parser = _TableParser()
    try:
        parser.feed(text)
        parser.close()
    except _Unclean:
        return text, ()
    if not parser.done:
        return text, ()
    return ''.join(parser.parts), tuple(parser.spans)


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
            if kind is BlockKind.TABLE:
                block_text, spans = table_markup(block_text)
            elif kind is BlockKind.FIGURE:
                spans = ()
            else:
                block_text, spans = markup(block_text)
            blocks.append(Block(kind=kind, text=block_text, source=source,
                                level=level, language=language, spans=spans))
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
