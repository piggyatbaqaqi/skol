"""Reads one Plazi treatment's GG-XML into the document model (GG-2).

Design: docs/plans/gg-xml-target.md §3.1 and §4.  The reader keeps what
Plazi said as Plazi said it (operator, 2026-12-16); mapping Plazi's
names to SKOL labels is the versioned label set's job (GG-3a).

* **Blocks** are the ``paragraph``, ``heading``, ``caption`` and
  ``table`` elements in reading order.  A ``heading`` inside a
  ``paragraph`` is a heading block; a ``table`` inside one is a table
  block after the paragraph's own text.  Paragraphs inside a ``key``
  or ``keyStep`` are key couplets.  MODS metadata is not read.
* **Assertions**, with origin ``plazi-curated`` when the document
  carries an ``IM.*_approvedBy`` mark and ``plazi-pensoft`` otherwise:
  the treatment (Plazi's treatment UUID, the document's ``docId``),
  then the innermost ``subSubSection`` type, verbatim.
* **Spans** are the inline elements, labelled with their GG names and
  carrying every attribute as metadata.  ``emphasis`` becomes
  ``italic`` and/or ``bold``.  A ``normalizedToken`` contributes its
  ``originalValue`` (the character as printed) to the text and keeps
  Plazi's normalized form as ``normalized``.
* **Source**: the element's GG ``id``, else its XML path; 1-based
  physical pages from ``pageId``/``lastPageId``; boxes from
  ``blockId``/``lastBlockId`` (``page.[x0,x1,y0,y1]``) or ``box``;
  printed pages from ``pageNumber``/``lastPageNumber``.  When every
  ``pageId`` in the document is 0, Pensoft never resolved the pages and
  all page information is left out.
"""
from __future__ import annotations

import dataclasses
import html
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from lxml import etree

from ingestors.document_model import (
    Assertion,
    Block,
    BlockKind,
    Box,
    Document,
    InlineSpan,
    Provenance,
    SourceKind,
    SourceSpan,
    assign_section_paths,
)
from ingestors.document_reader import ReadContext

READER_NAME = 'gg'
READER_VERSION = '1'
ENGINE = 'goldengate'

CURATED = 'plazi-curated'
PENSOFT = 'plazi-pensoft'

# Walked for the blocks inside them.
CONTAINERS: FrozenSet[str] = frozenset({
    'document', 'treatment', 'subSection', 'subSubSection', 'key',
    'keyStep',
})
# Elements that are blocks, or hold them; never spans.
BLOCK_TAGS: FrozenSet[str] = CONTAINERS | frozenset({
    'paragraph', 'heading', 'caption', 'table',
})
TABLE_TAGS: FrozenSet[str] = frozenset({
    'table', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td'})

_BOX = re.compile(r'\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)'
                  r'\s*,\s*([-\d.]+)\s*\]')
_BLOCK_ID = re.compile(r'^\s*(\d+)\s*\.\s*(\[.*\])\s*$')


def _local(element: etree._Element) -> str:
    return str(etree.QName(element).localname)


def _is_gg(element: object) -> bool:
    """An element in no namespace: GG-XML's own, not MODS."""
    return (isinstance(element, etree._Element)
            and isinstance(element.tag, str)
            and not element.tag.startswith('{'))


def _children(element: etree._Element) -> List[etree._Element]:
    return [c for c in element if _is_gg(c)]


def _collapse(text: str) -> str:
    return ' '.join(text.split())


def _attributes(element: etree._Element) -> Dict[str, str]:
    return {str(key): str(value) for key, value in element.attrib.items()}


# --- text and spans ---------------------------------------------------

_RawSpan = Tuple[int, int, str, Dict[str, str]]


@dataclasses.dataclass(frozen=True)
class _Text:
    """A block's text and the spans its markup makes."""

    text: str
    spans: Tuple[InlineSpan, ...] = ()


def _span_kinds(element: etree._Element) -> List[Tuple[str, Dict[str, str]]]:
    """The (label, metadata) of each span the element makes."""
    local = _local(element)
    metadata = _attributes(element)
    if local == 'emphasis':
        kinds = [label for label, attribute in
                 (('italic', 'italics'), ('bold', 'bold'))
                 if element.get(attribute) == 'true']
        return [(label, metadata) for label in kinds or ['emphasis']]
    if local == 'normalizedToken':
        metadata['normalized'] = _collapse(''.join(element.itertext()))
    return [(local, metadata)]


class _Builder:
    """Reads elements into raw text, noting where each inline element's
    text lies; :meth:`result` collapses whitespace and moves the spans
    with it."""

    def __init__(self, skip: FrozenSet[str], origin: str) -> None:
        self.skip = skip
        self.origin = origin
        self.parts: List[str] = []
        self.length = 0
        self.spans: List[_RawSpan] = []

    def add(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def contents(self, element: etree._Element) -> None:
        self.add(element.text or '')
        for child in element:
            if _is_gg(child) and _local(child) not in self.skip:
                self.marked(child)
            self.add(child.tail or '')

    def marked(self, element: etree._Element) -> None:
        start = self.length
        original = element.get('originalValue')
        if _local(element) == 'normalizedToken' and original is not None:
            self.add(original)
        else:
            self.contents(element)
        if _local(element) not in BLOCK_TAGS:
            for label, metadata in _span_kinds(element):
                self.spans.append((start, self.length, label, metadata))

    def result(self) -> _Text:
        raw = ''.join(self.parts)
        # Where each non-space character lands in the collapsed text.
        moved: List[int] = [-1] * len(raw)
        position = 0
        cursor = 0
        for word in raw.split():
            begin = raw.find(word, cursor)
            for offset in range(len(word)):
                moved[begin + offset] = position + offset
            position += len(word) + 1
            cursor = begin + len(word)
        found: List[InlineSpan] = []
        for start, end, label, metadata in self.spans:
            inside = [moved[i] for i in range(start, end) if moved[i] >= 0]
            if inside:
                found.append(InlineSpan(
                    start=inside[0], end=inside[-1] + 1, label=label,
                    origin=self.origin, metadata=tuple(metadata.items())))
        return _Text(_collapse(raw), tuple(found))


def _escaped(text: str) -> Tuple[str, List[int]]:
    """``text`` escaped for HTML, and where each of its offsets (and
    its end) lands in the escaped text."""
    pieces: List[str] = []
    moved: List[int] = []
    length = 0
    for char in text:
        moved.append(length)
        piece = html.escape(char, quote=False)
        pieces.append(piece)
        length += len(piece)
    moved.append(length)
    return ''.join(pieces), moved


# --- where a block came from ------------------------------------------

def _path(element: etree._Element) -> str:
    steps: List[str] = []
    node: Optional[etree._Element] = element
    while node is not None:
        parent = node.getparent()
        name = _local(node)
        if parent is None:
            steps.append(name)
        else:
            same = [c for c in parent if c.tag == node.tag]
            steps.append(f'{name}[{same.index(node) + 1}]')
        node = parent
    return '/' + '/'.join(reversed(steps))


def _int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def _box(page_id: Optional[int], text: Optional[str]) -> Optional[Box]:
    """A box from GG's ``[x0,x1,y0,y1]`` on 0-based page ``page_id``;
    None when either is missing or the box is malformed."""
    if page_id is None or page_id < 0 or not text:
        return None
    match = _BOX.search(text)
    if match is None:
        return None
    x0, x1, y0, y1 = (float(v) for v in match.groups())
    if x0 > x1 or y0 > y1:
        return None
    return Box(page_id + 1, x0, y0, x1, y1)


def _block_id_box(text: Optional[str]) -> Optional[Box]:
    """A box from a ``blockId`` (``page.[x0,x1,y0,y1]``)."""
    match = _BLOCK_ID.match(text or '')
    if match is None:
        return None
    return _box(int(match.group(1)), match.group(2))


@dataclasses.dataclass(frozen=True)
class _Pages:
    """Whether this document's page attributes say anything."""

    known: bool

    def _attr(self, elements: Sequence[etree._Element],
              name: str) -> Optional[str]:
        for element in elements:
            value = element.get(name)
            if value is not None:
                return str(value)
        return None

    def source(self, element: etree._Element,
               fallbacks: Sequence[etree._Element] = (),
               box_sources: Sequence[etree._Element] = ()) -> SourceSpan:
        """The source span of a block made from ``element``.  Page
        attributes the element lacks are taken from ``fallbacks``;
        ``box_sources`` are the paragraphs whose ``blockId`` boxes the
        block when the element has no box of its own."""
        identity = element.get('id') or _path(element)
        if not self.known:
            return SourceSpan(element=identity)
        chain = [element, *fallbacks]
        first = _int(self._attr(chain, 'pageId'))
        last = _int(self._attr(chain, 'lastPageId'))
        pages: Tuple[int, ...] = ()
        if first is not None and first >= 0:
            last = first if last is None or last < first else last
            pages = tuple(range(first + 1, last + 2))
        return SourceSpan(element=identity, pages=pages,
                          boxes=self._boxes(element, first, box_sources),
                          printed_pages=self._printed(chain))

    @staticmethod
    def _boxes(element: etree._Element, page_id: Optional[int],
               box_sources: Sequence[etree._Element]) -> Tuple[Box, ...]:
        found: List[Box] = []
        for name in ('blockId', 'lastBlockId'):
            box = _block_id_box(element.get(name))
            if box is not None:
                found.append(box)
        if not found:
            box = _box(page_id, element.get('box'))
            if box is not None:
                found.append(box)
        if not found:
            for source in box_sources:
                for name in ('blockId', 'lastBlockId'):
                    box = _block_id_box(source.get(name))
                    if box is not None and box not in found:
                        found.append(box)
        return tuple(found)

    def _printed(self, chain: Sequence[etree._Element]) -> Tuple[str, ...]:
        first = (self._attr(chain, 'pageNumber') or '').strip()
        last = (self._attr(chain, 'lastPageNumber') or '').strip()
        if not first:
            return ()
        if not last or last == first:
            return (first,)
        if first.isdigit() and last.isdigit() and int(first) < int(last):
            return tuple(str(n) for n in range(int(first), int(last) + 1))
        return (first, last)


# --- the walk ---------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Context:
    """What the enclosing elements say about a block."""

    treatment: Optional[Assertion] = None
    label: Optional[Assertion] = None
    in_key: bool = False

    def assertions(self) -> Tuple[Assertion, ...]:
        return tuple(a for a in (self.treatment, self.label) if a)


class _Walk:
    """One reading of one treatment."""

    def __init__(self, origin: str, pages: _Pages,
                 treatment_id: Optional[str]) -> None:
        self.origin = origin
        self.pages = pages
        self.treatment_id = treatment_id
        self.blocks: List[Block] = []

    def read(self, elements: Sequence[etree._Element],
             skip: FrozenSet[str] = frozenset()) -> _Text:
        builder = _Builder(skip, self.origin)
        for index, element in enumerate(elements):
            if index:
                builder.add(' ')
            builder.contents(element)
        return builder.result()

    def emit(self, kind: BlockKind, text: _Text, source: SourceSpan,
             ctx: _Context, level: Optional[int] = None) -> None:
        self.blocks.append(Block(
            kind=kind, text=text.text, source=source, level=level,
            assertions=ctx.assertions(), spans=text.spans))

    def walk(self, element: etree._Element, ctx: _Context) -> None:
        local = _local(element)
        if local == 'treatment' and self.treatment_id:
            ctx = dataclasses.replace(ctx, treatment=Assertion(
                layer='treatment', value=self.treatment_id,
                origin=self.origin))
        elif local == 'subSubSection' and element.get('type'):
            ctx = dataclasses.replace(ctx, label=Assertion(
                layer='block-label', value=element.get('type') or '',
                origin=self.origin))
        elif local in ('key', 'keyStep'):
            # Most keySteps stand in their section with no key around them.
            ctx = dataclasses.replace(ctx, in_key=True)
        if local in CONTAINERS:
            for child in _children(element):
                self.walk(child, ctx)
        elif local == 'paragraph':
            self.paragraph(element, ctx)
        elif local == 'heading':
            self.heading(element, ctx, ())
        elif local == 'caption':
            self.caption(element, ctx)
        elif local == 'table':
            self.table(element, ctx, ())
        elif any(_is_gg(d) and _local(d) in BLOCK_TAGS
                 for d in element.iterdescendants()):
            for child in _children(element):
                self.walk(child, ctx)
        else:
            self.paragraph(element, ctx)

    def paragraph(self, element: etree._Element, ctx: _Context) -> None:
        """Its headings, then its own text, then its tables."""
        nested = [c for c in _children(element)
                  if _local(c) in ('heading', 'table')]
        for child in nested:
            if _local(child) == 'heading':
                self.heading(child, ctx, (element,))
        text = self.read([element], frozenset({'heading', 'table'}))
        if text.text:
            kind = (BlockKind.KEY_COUPLET if ctx.in_key
                    else BlockKind.PARAGRAPH)
            self.emit(kind, text, self.pages.source(element), ctx)
        for child in nested:
            if _local(child) == 'table':
                self.table(child, ctx, (element,))

    def heading(self, element: etree._Element, ctx: _Context,
                parents: Sequence[etree._Element]) -> None:
        text = self.read([element])
        if not text.text:
            return
        level = _int(element.get('level'))
        self.emit(BlockKind.HEADING, text,
                  self.pages.source(element, parents, parents), ctx,
                  level=level if level is not None and level > 0 else 1)

    def caption(self, element: etree._Element, ctx: _Context) -> None:
        """Its paragraphs as one caption block."""
        paragraphs = [c for c in _children(element)
                      if _local(c) == 'paragraph']
        text = self.read(paragraphs or [element])
        if text.text:
            self.emit(BlockKind.CAPTION, text,
                      self.pages.source(element, (), paragraphs), ctx)

    def table(self, element: etree._Element, ctx: _Context,
              parents: Sequence[etree._Element]) -> None:
        """The table as HTML: structure and cell text only, with the
        cells' spans over their escaped text."""
        parts: List[str] = []
        spans: List[InlineSpan] = []
        length = 0

        def add(text: str) -> None:
            nonlocal length
            parts.append(text)
            length += len(text)

        def walk(node: etree._Element) -> None:
            local = _local(node)
            attrs = ''.join(
                f' {name}="{html.escape(node.get(name) or "")}"'
                for name in ('colspan', 'rowspan')
                if node.get(name) not in (None, '', '1'))
            add(f'<{local}{attrs}>')
            if local in ('th', 'td'):
                cell = self.read([node])
                escaped, moved = _escaped(cell.text)
                spans.extend(dataclasses.replace(
                    span, start=length + moved[span.start],
                    end=length + moved[span.end]) for span in cell.spans)
                add(escaped)
            else:
                for child in _children(node):
                    if _local(child) in TABLE_TAGS:
                        walk(child)
            add(f'</{local}>')

        walk(element)
        self.emit(BlockKind.TABLE, _Text(''.join(parts), tuple(spans)),
                  self.pages.source(element, parents), ctx)


# --- the reader -------------------------------------------------------

def _parse(output: Path) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False, no_network=True,
                             load_dtd=False, remove_comments=True,
                             remove_pis=True)
    try:
        root = etree.fromstring(output.read_bytes(), parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError(f'{output} is not well-formed XML: {exc}') from exc
    if not _is_gg(root) or _local(root) != 'document':
        raise ValueError(
            f'{output} is not GG-XML: its root is <{_local(root)}>, '
            f'not <document>')
    return root


def _route(root: etree._Element) -> str:
    """Curated when a curator approved any facet, else Pensoft's
    automatic import."""
    approved = any(str(key).startswith('IM.')
                   and str(key).endswith('_approvedBy')
                   for key in root.attrib)
    return CURATED if approved else PENSOFT


def _pages_known(root: etree._Element) -> bool:
    """False when every ``pageId`` is 0: Pensoft never resolved them."""
    ids = {element.get('pageId', '').strip() for element in root.iter()
           if _is_gg(element) and element.get('pageId') is not None}
    return not ids <= {'0'}


class GgReader:
    """Reads a Plazi treatment's GG-XML (``treatment.xml``) into a
    :class:`~ingestors.document_model.Document`."""

    name = READER_NAME
    version = READER_VERSION
    source_kind = SourceKind.GG_XML

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document for ``context`` from the GG-XML at ``output``.
        ``context.source_pdf`` is not used: the XML is the source."""
        root = _parse(output)
        walk = _Walk(_route(root), _Pages(_pages_known(root)),
                     root.get('docId'))
        walk.walk(root, _Context())
        lang = (root.get('docLanguage') or '').strip()
        return Document(
            doc_id=context.doc_id,
            blocks=assign_section_paths(walk.blocks),
            provenance=Provenance(
                source_kind=SourceKind.GG_XML,
                engine=ENGINE,
                engine_version=root.get('docVersion') or '',
                reader=self.name,
                reader_version=self.version,
                recorded_at=context.recorded_at,
                languages=(lang,) if lang else context.languages))
