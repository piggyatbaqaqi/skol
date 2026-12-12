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
* A figure's text is empty: its caption is a block of its own.  A
  caption Docling nests inside the picture, instead of linking it, is
  read too, right after its figure (2026-12-12).  Other text inside a
  picture (tree labels, axis text) is left out; E6-1a-6 decides about
  it.
* A block's element is the item's reference in the Docling JSON
  (``#/texts/3``), so the item can be found again.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from docling_core.types.doc import (
    ContentLayer,
    CoordOrigin,
    DocItem,
    DoclingDocument,
    ListItem,
    NodeItem,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

from ingestors.document_model import (
    Assertion,
    Block,
    BlockKind,
    Box,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
    assign_section_paths,
)
from ingestors.document_reader import ReadContext

READER_NAME = 'docling_reader'
READER_VERSION = '2'   # 2: captions nested in pictures
ENGINE = 'docling'
LAYOUT_ORIGIN = 'ocr-layout'

_KINDS: Dict[str, BlockKind] = {
    'title': BlockKind.HEADING,
    'section_header': BlockKind.HEADING,
    'text': BlockKind.PARAGRAPH,
    'paragraph': BlockKind.PARAGRAPH,
    'list_item': BlockKind.LIST_ITEM,
    'table': BlockKind.TABLE,
    'picture': BlockKind.FIGURE,
    'chart': BlockKind.FIGURE,
    'caption': BlockKind.CAPTION,
}


def block_kind_for(label: str) -> Tuple[BlockKind, Optional[Assertion]]:
    """The block kind for a Docling item label, and the ``layout``
    assertion to attach when the kind doesn't say what the item is."""
    kind = _KINDS.get(label)
    if kind is not None:
        return kind, None
    return BlockKind.PARAGRAPH, Assertion(
        layer='layout', value=label, origin=LAYOUT_ORIGIN)


def _boxes(item: DocItem, doc: DoclingDocument) -> Tuple[Box, ...]:
    """The item's boxes in points from the page's top left."""
    boxes: List[Box] = []
    for prov in item.prov:
        bbox = prov.bbox
        if bbox.coord_origin is CoordOrigin.BOTTOMLEFT:
            bbox = bbox.to_top_left_origin(
                page_height=doc.pages[prov.page_no].size.height)
        boxes.append(Box(page=prov.page_no, x0=bbox.l, y0=bbox.t,
                         x1=bbox.r, y1=bbox.b))
    return tuple(boxes)


def _text(item: DocItem, kind: BlockKind, doc: DoclingDocument) -> str:
    if isinstance(item, TableItem):
        return item.export_to_html(doc=doc)
    if kind is BlockKind.FIGURE or not isinstance(item, TextItem):
        return ''
    if isinstance(item, ListItem) and item.enumerated and item.marker:
        return f'{item.marker} {item.text}'
    return item.text


def _level(item: DocItem, kind: BlockKind) -> Optional[int]:
    if kind is not BlockKind.HEADING:
        return None
    if isinstance(item, SectionHeaderItem):
        return max(1, int(item.level))
    return 1   # a title


def _inside_picture(item: NodeItem, doc: DoclingDocument) -> bool:
    """Whether ``item`` is a descendant of a picture."""
    parent = item.parent
    while parent is not None:
        node = parent.resolve(doc)
        if isinstance(node, PictureItem):
            return True
        parent = node.parent
    return False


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
        if not context.engine_version:
            raise ValueError(
                'reading Docling output needs context.engine_version')
        doc = DoclingDocument.load_from_json(output)
        blocks: List[Block] = []
        for item, _depth in doc.iterate_items(
                included_content_layers={ContentLayer.BODY,
                                         ContentLayer.FURNITURE},
                traverse_pictures=True):
            if not isinstance(item, DocItem):
                continue
            kind, assertion = block_kind_for(item.label.value)
            if kind is not BlockKind.CAPTION and _inside_picture(item, doc):
                continue
            boxes = _boxes(item, doc)
            blocks.append(Block(
                kind=kind,
                text=_text(item, kind, doc),
                source=SourceSpan(boxes=boxes, element=item.self_ref),
                level=_level(item, kind),
                assertions=(assertion,) if assertion else (),
            ))
        return Document(
            doc_id=context.doc_id,
            blocks=assign_section_paths(blocks),
            provenance=Provenance(
                source_kind=self.source_kind,
                engine=ENGINE,
                engine_version=context.engine_version,
                reader=self.name,
                reader_version=self.version,
                recorded_at=context.recorded_at,
                languages=context.languages,
                min_ppi=context.min_ppi,
            ),
        )
