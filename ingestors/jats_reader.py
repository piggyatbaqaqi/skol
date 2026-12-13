"""Reads JATS and TaxPub XML into the document model (E6-1b).

Design: docs/plans/jats-reader.md.

The reader walks the XML element by element.  It shares knowledge with
``ingestors/jats_to_yedda.py`` (the TaxPub namespace, both treatment
forms, key detection, skipping ``object-id``) but not its walk, which
works a whole section at a time.

* **Text** is the element's text with inline markup removed and
  whitespace collapsed.  Inline spans are a later part of E6-1b.
* **Section paths** are the headings of the enclosing XML elements, so
  an untitled section is not filed under its sibling's title.
* **Source spans** are XML paths: local names, ``tp:`` for TaxPub, and
  the 1-based position among same-named siblings for every step below
  the root.
* **Assertions**, in this order: the article part (origin ``jats``);
  the innermost ``sec-type``, verbatim (origin ``jats-sec-type``), or
  ``nomenclature`` (origin ``taxpub``); and the treatment ordinal.
"""
from __future__ import annotations

import dataclasses
import html
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

from lxml import etree

from ingestors.document_model import (
    Assertion,
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.document_reader import ReadContext

READER_NAME = 'jats'
READER_VERSION = '1'

TP_NS = 'http://www.plazi.org/taxpub'
XML_LANG = '{http://www.w3.org/XML/1998/namespace}lang'

# Never read: identifiers, images and metadata.
SKIPPED: FrozenSet[str] = frozenset({
    'object-id', 'graphic', 'inline-graphic', 'media', 'treatment-meta',
    'kwd-group', 'permissions', 'counts', 'custom-meta-group',
})
# Read by their parent rather than on their own.
CONSUMED: FrozenSet[str] = frozenset({'title', 'label'})
# Containers whose children are walked as they come.
CONTAINERS: FrozenSet[str] = frozenset({
    'boxed-text', 'fn-group', 'fn', 'app-group', 'glossary', 'def-list',
    'disp-quote', 'fig-group', 'table-wrap-group', 'alternatives',
    'floats-group', 'table-wrap-foot', 'statement', 'notes',
})
# Sections: a title becomes a heading one level down.
SECTIONS: FrozenSet[str] = frozenset({
    'sec', 'ack', 'app', 'abstract', 'trans-abstract', 'ref-list',
    'treatment-sec',
})
# Elements that make blocks; an unknown element holding one of these
# is walked as a container, otherwise read as a paragraph.
BLOCK_TAGS: FrozenSet[str] = SECTIONS | CONTAINERS | frozenset({
    'p', 'list', 'list-item', 'fig', 'table-wrap', 'ref',
    'supplementary-material', 'taxon-treatment', 'disp-formula',
})
TABLE_TAGS: FrozenSet[str] = frozenset({
    'table', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td'})
TEXT_SKIP: FrozenSet[str] = frozenset({'object-id'})
# Fields that publishers write back to back with nothing between them
# (``<surname>Dai</surname><given-names>YC</given-names>``): two in a
# row with no text between are read with a space.
FIELDS: FrozenSet[str] = frozenset({
    'name', 'string-name', 'surname', 'given-names', 'prefix', 'suffix',
    'collab', 'etal', 'person-group', 'year', 'source', 'volume', 'issue',
    'fpage', 'lpage', 'article-title', 'chapter-title', 'publisher-name',
    'publisher-loc', 'pub-id', 'edition', 'comment', 'date-in-citation',
    'conf-name', 'page-range', 'elocation-id', 'label', 'title', 'p',
    'list-item', 'tr', 'th', 'td', 'caption', 'mixed-citation',
    'element-citation', 'nomenclature-citation', 'taxon-name',
    'taxon-authority', 'taxon-status',
})


def _local(element: etree._Element) -> str:
    return str(etree.QName(element).localname)


def _is_tp(element: etree._Element) -> bool:
    return bool(etree.QName(element).namespace == TP_NS)


def _children(element: etree._Element) -> List[etree._Element]:
    """Element children only: no comments or processing
    instructions."""
    return [c for c in element if isinstance(c.tag, str)]


def _collapse(text: str) -> str:
    return ' '.join(text.split())


def _raw_text(element: etree._Element, skip: FrozenSet[str]) -> str:
    parts: List[str] = [element.text or '']
    after_field = False
    for child in element:
        if isinstance(child.tag, str):
            local = _local(child)
            if local == 'break':
                parts.append(' ')
            elif local not in skip:
                if after_field and local in FIELDS:
                    parts.append(' ')
                parts.append(_raw_text(child, skip))
            after_field = local in FIELDS and not child.tail
        else:
            after_field = after_field and not child.tail
        parts.append(child.tail or '')
    return ''.join(parts)


def _text(element: Optional[etree._Element],
          skip: FrozenSet[str] = TEXT_SKIP) -> str:
    """The element's text without markup, whitespace collapsed."""
    if element is None:
        return ''
    return _collapse(_raw_text(element, skip))


def _child(element: Optional[etree._Element],
           local: str) -> Optional[etree._Element]:
    if element is None:
        return None
    for child in _children(element):
        if _local(child) == local:
            return child
    return None


def _path(element: etree._Element) -> str:
    steps: List[str] = []
    node: Optional[etree._Element] = element
    while node is not None:
        parent = node.getparent()
        name = ('tp:' if _is_tp(node) else '') + _local(node)
        if parent is None:
            steps.append(name)
        else:
            same = [c for c in parent if c.tag == node.tag]
            steps.append(f'{name}[{same.index(node) + 1}]')
        node = parent
    return '/' + '/'.join(reversed(steps))


def _sec_type(element: etree._Element) -> str:
    return (element.get('sec-type') or '').strip().strip('﻿').strip()


def _table_html(element: etree._Element) -> str:
    """The table as HTML: table structure and cell text only."""
    local = _local(element)
    if local in ('th', 'td'):
        inner = html.escape(_text(element), quote=False)
    else:
        inner = ''.join(_table_html(c) for c in _children(element)
                        if _local(c) in TABLE_TAGS)
    attrs = ''.join(
        f' {name}="{html.escape(element.get(name) or "")}"'
        for name in ('colspan', 'rowspan')
        if element.get(name) not in (None, '', '1'))
    return f'<{local}{attrs}>{inner}</{local}>'


@dataclasses.dataclass(frozen=True)
class _Context:
    """What the enclosing elements say about a block."""

    part: str
    headings: Tuple[str, ...]
    label: Optional[Assertion] = None
    treatment: Optional[Assertion] = None
    in_key: bool = False

    def assertions(self) -> Tuple[Assertion, ...]:
        found = [Assertion(layer='article', value=self.part, origin='jats')]
        if self.label is not None:
            found.append(self.label)
        if self.treatment is not None:
            found.append(self.treatment)
        return tuple(found)


_Handler = Callable[['_Walk', etree._Element, '_Context'], None]


class _Walk:
    """One reading of one article."""

    def __init__(self) -> None:
        self.blocks: List[Block] = []
        self.treatments = 0

    # --- emitting -----------------------------------------------------

    def emit(self, kind: BlockKind, text: str, element: etree._Element,
             ctx: _Context) -> None:
        heading = kind is BlockKind.HEADING
        self.blocks.append(Block(
            kind=kind, text=text, source=SourceSpan(element=_path(element)),
            section_path=ctx.headings,
            level=len(ctx.headings) + 1 if heading else None,
            assertions=ctx.assertions()))

    def heading(self, text: str, element: etree._Element,
                ctx: _Context) -> _Context:
        """Emit a heading; the context for what it heads."""
        if not text:
            return ctx
        self.emit(BlockKind.HEADING, text, element, ctx)
        return dataclasses.replace(ctx, headings=ctx.headings + (text,))

    def caption(self, element: etree._Element, ctx: _Context) -> None:
        """A label and caption as one caption block."""
        label = _child(element, 'label')
        caption = _child(element, 'caption')
        text = _collapse(f'{_text(label)} {_text(caption)}')
        anchor = caption if caption is not None else label
        if text and anchor is not None:
            self.emit(BlockKind.CAPTION, text, anchor, ctx)

    # --- walking ------------------------------------------------------

    def children(self, element: etree._Element, ctx: _Context) -> None:
        for child in _children(element):
            self.walk(child, ctx)

    def walk(self, element: etree._Element, ctx: _Context) -> None:
        local = _local(element)
        if local in SKIPPED or local in CONSUMED:
            return
        handler = HANDLERS.get(local)
        if handler is not None:
            handler(self, element, ctx)
        elif local in SECTIONS or (local in CONTAINERS
                                   and _child(element, 'title') is not None):
            self.section(element, ctx)
        elif local in CONTAINERS:
            label = _child(element, 'label')
            if label is not None:
                self.paragraph(label, ctx)
            self.children(element, ctx)
        elif any(
                isinstance(d.tag, str) and _local(d) in BLOCK_TAGS
                for d in element.iterdescendants()):
            self.children(element, ctx)
        else:
            self.paragraph(element, ctx)

    def section(self, element: etree._Element, ctx: _Context) -> None:
        sec_type = _sec_type(element)
        title = _child(element, 'title')
        label = _child(element, 'label')
        if sec_type:
            ctx = dataclasses.replace(ctx, label=Assertion(
                layer='block-label', value=sec_type,
                origin='jats-sec-type'))
            if sec_type.lower() == 'taxon-treatment':
                self.treatments += 1
                ctx = dataclasses.replace(ctx, treatment=Assertion(
                    layer='treatment', value=str(self.treatments),
                    origin='jats-sec-type'))
        lowered = sec_type.lower()
        if ('key to' in lowered or lowered == 'key'
                or _text(title).lower().startswith('key to')):
            ctx = dataclasses.replace(ctx, in_key=True)
        anchor = title if title is not None else label
        if anchor is not None:
            ctx = self.heading(
                _collapse(f'{_text(label)} {_text(title)}'), anchor, ctx)
        self.children(element, ctx)

    def paragraph(self, element: etree._Element, ctx: _Context) -> None:
        text = _text(element)
        if text:
            kind = (BlockKind.KEY_COUPLET if ctx.in_key
                    else BlockKind.PARAGRAPH)
            self.emit(kind, text, element, ctx)

    def list_(self, element: etree._Element, ctx: _Context) -> None:
        for item in _children(element):
            if _local(item) != 'list-item':
                self.walk(item, ctx)
                continue
            text = _text(item, TEXT_SKIP | {'list'})
            if text:
                self.emit(BlockKind.LIST_ITEM, text, item, ctx)
            for nested in _children(item):
                if _local(nested) == 'list':
                    self.list_(nested, ctx)

    def fig(self, element: etree._Element, ctx: _Context) -> None:
        self.emit(BlockKind.FIGURE, '', element, ctx)
        self.caption(element, ctx)

    def supplementary(self, element: etree._Element, ctx: _Context) -> None:
        """Its label and caption as a caption, then the rest (an
        attribution, a statement) as it comes."""
        self.caption(element, ctx)
        for child in _children(element):
            if _local(child) != 'caption':
                self.walk(child, ctx)

    def table_wrap(self, element: etree._Element, ctx: _Context) -> None:
        is_key = ctx.in_key or element.get('content-type') == 'key'
        captioned = False
        for child in _children(element):
            local = _local(child)
            if local in ('label', 'caption'):
                if not captioned:
                    self.caption(element, ctx)
                    captioned = True
            elif local == 'table':
                self.table(child, ctx, is_key)
            else:
                self.walk(child, ctx)

    def table(self, element: etree._Element, ctx: _Context,
              is_key: bool) -> None:
        if not is_key:
            self.emit(BlockKind.TABLE, _table_html(element), element, ctx)
            return
        for row in element.iter('{*}tr'):
            text = _collapse(' '.join(
                _text(cell) for cell in _children(row)
                if _local(cell) in ('td', 'th')))
            if text:
                self.emit(BlockKind.KEY_COUPLET, text, row, ctx)

    def ref(self, element: etree._Element, ctx: _Context) -> None:
        text = _text(element)
        if text:
            self.emit(BlockKind.LIST_ITEM, text, element, ctx)

    def taxon_treatment(self, element: etree._Element,
                        ctx: _Context) -> None:
        self.treatments += 1
        ctx = dataclasses.replace(ctx, treatment=Assertion(
            layer='treatment', value=str(self.treatments), origin='taxpub'))
        heads = ctx
        for child in _children(element):
            if _local(child) == 'nomenclature':
                heads = self.nomenclature(child, ctx)
            else:
                self.walk(child, heads)

    def nomenclature(self, element: etree._Element,
                     ctx: _Context) -> _Context:
        """Its name, authority and status as a heading, then each
        nomenclature citation as a paragraph; the context for the rest
        of the treatment."""
        named = dataclasses.replace(ctx, label=Assertion(
            layer='block-label', value='nomenclature', origin='taxpub'))
        heads = self.heading(
            _text(element, TEXT_SKIP | {'nomenclature-citation-list'}),
            element, named)
        for citation in element.iter(f'{{{TP_NS}}}nomenclature-citation'):
            self.paragraph(citation, heads)
        return dataclasses.replace(heads, label=ctx.label)

    # --- the article --------------------------------------------------

    def article(self, root: etree._Element) -> None:
        meta = _child(_child(root, 'front'), 'article-meta')
        ctx = _Context(part='front', headings=())
        title = _child(_child(meta, 'title-group'), 'article-title')
        if title is not None:
            ctx = self.heading(_text(title), title, ctx)
        if meta is not None:
            for abstract in _children(meta):
                if _local(abstract) in ('abstract', 'trans-abstract'):
                    self.section(
                        abstract, dataclasses.replace(ctx, part='abstract'))
        body = _child(root, 'body')
        if body is not None:
            self.children(body, dataclasses.replace(ctx, part='body'))
        back = _child(root, 'back')
        if back is not None:
            for child in _children(back):
                part = ('references' if _local(child) == 'ref-list'
                        else 'back')
                self.walk(child, dataclasses.replace(ctx, part=part))


HANDLERS: Dict[str, _Handler] = {
    'p': _Walk.paragraph,
    'list': _Walk.list_,
    'fig': _Walk.fig,
    'supplementary-material': _Walk.supplementary,
    'table-wrap': _Walk.table_wrap,
    'ref': _Walk.ref,
    'taxon-treatment': _Walk.taxon_treatment,
}


def _parse(output: Path) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False, no_network=True,
                             remove_comments=True)
    try:
        root = etree.fromstring(output.read_bytes(), parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError(f'{output} is not well-formed XML: {exc}') from exc
    if _local(root) != 'article':
        raise ValueError(
            f'{output} is not JATS: its root is <{_local(root)}>, '
            f'not <article>')
    return root


class JatsReader:
    """Reads an ``article.xml`` in a JATS-family format (plain JATS or
    TaxPub) into a :class:`~ingestors.document_model.Document`."""

    name = READER_NAME
    version = READER_VERSION
    source_kind = SourceKind.JATS

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document for ``context`` from the XML at ``output``.
        ``context.source_pdf`` is not used: the XML is the source."""
        root = _parse(output)
        walk = _Walk()
        walk.article(root)
        taxpub = any(isinstance(e.tag, str) and _is_tp(e)
                     for e in root.iter())
        lang = root.get(XML_LANG)
        return Document(
            doc_id=context.doc_id,
            blocks=tuple(walk.blocks),
            provenance=Provenance(
                source_kind=SourceKind.JATS,
                engine='taxpub' if taxpub else 'jats',
                engine_version=root.get('dtd-version') or '',
                reader=READER_NAME,
                reader_version=READER_VERSION,
                recorded_at=context.recorded_at,
                languages=(lang,) if lang else context.languages))
