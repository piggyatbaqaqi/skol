"""Tests for ingestors/docling_reader.py (E6-1a-3).

The input is a small synthetic Docling document built with docling-core
and saved as JSON, as Docling saves its own.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import pytest
from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.docling_reader import (  # noqa: E402
    READER_NAME,
    READER_VERSION,
    DoclingReader,
    block_kind_for,
)
from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Box,
    Document,
    SourceKind,
)
from ingestors.document_reader import ReadContext  # noqa: E402

NOT_YET = pytest.mark.xfail(
    strict=True, reason='E6-1a-3: Docling reader not implemented yet')

PAGE_HEIGHT = 800.0


def _prov(page: int, top: float, bottom: float,
          origin: CoordOrigin = CoordOrigin.BOTTOMLEFT) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(l=50, t=top, r=550, b=bottom, coord_origin=origin),
        charspan=(0, 0))


def _synthetic() -> DoclingDocument:
    """Two pages with a running head and foot, the main body kinds, a
    footnote, a numbered and a bulleted list item, and one box measured
    from the top left."""
    doc = DoclingDocument(name='synthetic')
    for page in (1, 2):
        doc.add_page(page_no=page, size=Size(width=600, height=PAGE_HEIGHT))
    furniture = ContentLayer.FURNITURE
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text='MYCOTAXON 12',
                 prov=_prov(1, 790, 780), content_layer=furniture)
    doc.add_title(text='A new Agaricus', prov=_prov(1, 750, 730))
    doc.add_heading(text='Taxonomy', level=1, prov=_prov(1, 700, 680))
    doc.add_text(label=DocItemLabel.TEXT, text='Pileus 3–5 cm.',
                 prov=_prov(1, 600, 580))
    caption = doc.add_text(label=DocItemLabel.CAPTION,
                           text='Fig. 1. Spores.', prov=_prov(1, 300, 290))
    doc.add_picture(caption=caption, prov=_prov(1, 500, 310))
    doc.add_text(label=DocItemLabel.FOOTNOTE, text='* Corresponding author.',
                 prov=_prov(1, 60, 50))
    doc.add_text(label=DocItemLabel.PAGE_FOOTER, text='12',
                 prov=_prov(1, 30, 20), content_layer=furniture)
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text='13 Smith',
                 prov=_prov(2, 790, 780), content_layer=furniture)
    doc.add_heading(text='Agaricus alba', level=2, prov=_prov(2, 760, 740))
    cells = [
        TableCell(text=text, start_row_offset_idx=row,
                  end_row_offset_idx=row + 1, start_col_offset_idx=col,
                  end_col_offset_idx=col + 1, row_span=1, col_span=1)
        for row, values in enumerate([['Species', 'Spores'],
                                      ['A. alba', '5–7 µm']])
        for col, text in enumerate(values)]
    doc.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=cells),
                  prov=_prov(2, 700, 600))
    numbered = doc.add_list_group()
    doc.add_list_item(text='S. castaneum Burt, n. sp.', enumerated=True,
                      marker='5.', parent=numbered, prov=_prov(2, 500, 490))
    bulleted = doc.add_list_group()
    doc.add_list_item(text='Lamellae free.', marker='•', parent=bulleted,
                      prov=_prov(2, 480, 470))
    doc.add_text(label=DocItemLabel.TEXT, text='Measured from the top.',
                 prov=_prov(2, 100, 120, CoordOrigin.TOPLEFT))
    return doc


CONTEXT = ReadContext(
    doc_id='doc-1', source_pdf=Path('paper.pdf'),
    recorded_at='2026-12-11T00:00:00+00:00', engine_version='2.66.0',
    languages=('en',), min_ppi=None)


@pytest.fixture
def read(tmp_path: Path) -> Document:
    path = tmp_path / 'paper.docling.json'
    _synthetic().save_as_json(path)
    return DoclingReader().read(path, CONTEXT)


def _by_text(doc: Document, text: str) -> Block:
    matches = [b for b in doc.blocks if b.text == text]
    assert len(matches) == 1, text
    return matches[0]


def _layout(block: Block) -> List[str]:
    return [a.value for a in block.assertions if a.layer == 'layout']


# ---------------------------------------------------------------------
# Label -> block kind
# ---------------------------------------------------------------------

@NOT_YET
@pytest.mark.parametrize('label, kind', [
    ('title', BlockKind.HEADING),
    ('section_header', BlockKind.HEADING),
    ('text', BlockKind.PARAGRAPH),
    ('paragraph', BlockKind.PARAGRAPH),
    ('list_item', BlockKind.LIST_ITEM),
    ('table', BlockKind.TABLE),
    ('picture', BlockKind.FIGURE),
    ('chart', BlockKind.FIGURE),
    ('caption', BlockKind.CAPTION),
])
def test_labels_with_a_kind_of_their_own(label: str, kind: BlockKind) -> None:
    assert block_kind_for(label) == (kind, None)


@NOT_YET
@pytest.mark.parametrize('label', [
    'footnote', 'document_index', 'code', 'formula',
    'page_header', 'page_footer',
    # Anything else Docling may emit is kept, never dropped.
    'reference', 'handwritten_text', 'form',
])
def test_other_labels_are_paragraphs_with_a_layout_assertion(
        label: str) -> None:
    assert block_kind_for(label) == (
        BlockKind.PARAGRAPH,
        Assertion(layer='layout', value=label, origin='ocr-layout'))


# ---------------------------------------------------------------------
# Reading a document
# ---------------------------------------------------------------------

@NOT_YET
def test_blocks_follow_docling_reading_order(read: Document) -> None:
    kinds: List[Tuple[BlockKind, str]] = [
        (b.kind, b.text) for b in read.blocks
        if b.kind not in (BlockKind.TABLE, BlockKind.FIGURE)]
    assert kinds == [
        (BlockKind.PARAGRAPH, 'MYCOTAXON 12'),
        (BlockKind.HEADING, 'A new Agaricus'),
        (BlockKind.HEADING, 'Taxonomy'),
        (BlockKind.PARAGRAPH, 'Pileus 3–5 cm.'),
        (BlockKind.CAPTION, 'Fig. 1. Spores.'),
        (BlockKind.PARAGRAPH, '* Corresponding author.'),
        (BlockKind.PARAGRAPH, '12'),
        (BlockKind.PARAGRAPH, '13 Smith'),
        (BlockKind.HEADING, 'Agaricus alba'),
        (BlockKind.LIST_ITEM, '5. S. castaneum Burt, n. sp.'),
        (BlockKind.LIST_ITEM, 'Lamellae free.'),
        (BlockKind.PARAGRAPH, 'Measured from the top.'),
    ]
    assert [b.kind for b in read.blocks].count(BlockKind.TABLE) == 1
    assert [b.kind for b in read.blocks].count(BlockKind.FIGURE) == 1


@NOT_YET
def test_running_heads_and_feet_are_kept_with_layout_assertions(
        read: Document) -> None:
    # The layout filter (E6-2) drops them, after reading printed page
    # numbers from them.
    assert _layout(_by_text(read, 'MYCOTAXON 12')) == ['page_header']
    assert _layout(_by_text(read, '12')) == ['page_footer']
    assert _layout(_by_text(read, '13 Smith')) == ['page_header']
    origins = {a.origin for b in read.blocks for a in b.assertions}
    assert origins == {'ocr-layout'}


@NOT_YET
def test_footnote_is_a_paragraph_with_a_layout_assertion(
        read: Document) -> None:
    assert _layout(_by_text(read, '* Corresponding author.')) == ['footnote']


@NOT_YET
def test_body_text_carries_no_assertion(read: Document) -> None:
    assert _by_text(read, 'Pileus 3–5 cm.').assertions == ()


@NOT_YET
def test_heading_levels(read: Document) -> None:
    assert _by_text(read, 'A new Agaricus').level == 1   # a title
    assert _by_text(read, 'Taxonomy').level == 1
    assert _by_text(read, 'Agaricus alba').level == 2


@NOT_YET
def test_section_paths(read: Document) -> None:
    assert _by_text(read, 'Pileus 3–5 cm.').section_path == ('Taxonomy',)
    assert _by_text(read, 'Lamellae free.').section_path == (
        'Taxonomy', 'Agaricus alba')


@NOT_YET
def test_list_items_keep_numbers_and_drop_bullets(read: Document) -> None:
    items = [b.text for b in read.blocks if b.kind is BlockKind.LIST_ITEM]
    assert items == ['5. S. castaneum Burt, n. sp.', 'Lamellae free.']


@NOT_YET
def test_table_text_is_html(read: Document) -> None:
    (table,) = [b for b in read.blocks if b.kind is BlockKind.TABLE]
    assert table.text.startswith('<table')
    assert '<td>A. alba</td>' in table.text
    assert '5–7 µm' in table.text


@NOT_YET
def test_figure_block(read: Document) -> None:
    (figure,) = [b for b in read.blocks if b.kind is BlockKind.FIGURE]
    assert figure.source.boxes == (Box(page=1, x0=50, y0=300, x1=550,
                                       y1=490),)


@NOT_YET
def test_boxes_are_points_from_the_top_left(read: Document) -> None:
    # Docling measured t=600, b=580 from the bottom of an 800 pt page.
    assert _by_text(read, 'Pileus 3–5 cm.').source.boxes == (
        Box(page=1, x0=50, y0=200, x1=550, y1=220),)


@NOT_YET
def test_top_left_boxes_are_kept(read: Document) -> None:
    assert _by_text(read, 'Measured from the top.').source.boxes == (
        Box(page=2, x0=50, y0=100, x1=550, y1=120),)


@NOT_YET
def test_provenance(read: Document) -> None:
    prov = read.provenance
    assert prov.source_kind is SourceKind.BORN_DIGITAL
    assert (prov.engine, prov.engine_version) == ('docling', '2.66.0')
    assert (prov.reader, prov.reader_version) == (READER_NAME, READER_VERSION)
    assert prov.recorded_at == '2026-12-11T00:00:00+00:00'
    assert prov.languages == ('en',)
    assert prov.confidence is None
    assert prov.min_ppi is None
    assert prov.text_layer_discarded is False
    assert read.doc_id == 'doc-1'


@NOT_YET
def test_blocks_carry_no_confidence_or_language(read: Document) -> None:
    # Docling's JSON records neither per item.
    assert {b.confidence for b in read.blocks} == {None}
    assert {b.language for b in read.blocks} == {None}


@NOT_YET
def test_needs_the_engine_version(tmp_path: Path) -> None:
    path = tmp_path / 'paper.docling.json'
    _synthetic().save_as_json(path)
    context = ReadContext(doc_id='doc-1', source_pdf=Path('paper.pdf'),
                          recorded_at='2026-12-11T00:00:00+00:00')
    with pytest.raises(ValueError, match='engine_version'):
        DoclingReader().read(path, context)


@NOT_YET
def test_result_survives_a_round_trip(read: Document) -> None:
    assert Document.from_dict(read.to_dict()) == read
