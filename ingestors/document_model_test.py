"""Tests for ingestors/document_model.py (E6-1a-1, Experiment 6 plan §8.8
item 1 and §8.1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    SCHEMA,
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

LINE = SourceSpan(lines=(1, 1))


def _block(kind: BlockKind = BlockKind.PARAGRAPH, text: str = 'Pileus 3–5 cm.',
           level: Optional[int] = None, **kw: Any) -> Block:
    return Block(kind=kind, text=text, source=kw.pop('source', LINE),
                 level=level, **kw)


def _heading(text: str, level: int) -> Block:
    return _block(BlockKind.HEADING, text, level=level)


def _provenance(**kw: Any) -> Provenance:
    fields: Dict[str, Any] = dict(
        source_kind=SourceKind.SCAN, engine='olmocr', engine_version='0.0',
        reader='olmocr-markdown', reader_version='1',
        recorded_at='2026-11-24T00:00:00Z')
    fields.update(kw)
    return Provenance(**fields)


def _document() -> Document:
    """One of everything, so round trips cover every field."""
    blocks = (
        _heading('Taxonomy', 1),
        _block(BlockKind.PARAGRAPH, 'Amanita nova sp. nov.',
               source=SourceSpan(boxes=(Box(3, 10.0, 20.0, 300.0, 40.0),)),
               assertions=(Assertion('treatment', 'start', 'taxpub'),
                           Assertion('block-label', 'Nomenclature',
                                     'jats-sec-type', label_set='v4')),
               confidence=0.91, language='la'),
        _heading('Key to species', 2),
        _block(BlockKind.KEY_COUPLET, '1. Spores smooth ... 2',
               source=SourceSpan(element='/article/body/sec[3]/p[1]')),
        _block(BlockKind.LIST_ITEM, 'Holotype: NY 123'),
        _block(BlockKind.TABLE, '| a | b |\n|---|---|\n| 1 | 2 |',
               source=SourceSpan(boxes=(Box(4, 0, 0, 1, 1),
                                        Box(5, 0, 0, 1, 1)))),
        _block(BlockKind.FIGURE, 'Basidiospores'),
        _block(BlockKind.CAPTION, 'Fig. 1. Basidiospores. Bar = 10 µm.'),
    )
    return Document(
        doc_id='doc-1', blocks=assign_section_paths(blocks),
        provenance=_provenance(languages=('en', 'la'), confidence=0.87,
                               min_ppi=300, text_layer_discarded=True))


# ---------------------------------------------------------------------
# Validation: a block that can't be what it claims is refused at once
# ---------------------------------------------------------------------

def test_heading_requires_a_level() -> None:
    with pytest.raises(ValueError):
        _block(BlockKind.HEADING, 'Taxonomy')


@pytest.mark.parametrize('level', [0, -1])
def test_heading_level_is_positive(level: int) -> None:
    with pytest.raises(ValueError):
        _heading('Taxonomy', level)


def test_level_is_forbidden_off_a_heading() -> None:
    with pytest.raises(ValueError):
        _block(BlockKind.PARAGRAPH, level=2)


@pytest.mark.parametrize('confidence', [-0.01, 1.01])
def test_block_confidence_is_a_probability(confidence: float) -> None:
    with pytest.raises(ValueError):
        _block(confidence=confidence)


def test_source_span_must_say_something() -> None:
    with pytest.raises(ValueError):
        SourceSpan()


@pytest.mark.parametrize('lines', [(0, 1), (3, 2)])
def test_line_range_is_one_based_and_ordered(lines: Any) -> None:
    with pytest.raises(ValueError):
        SourceSpan(lines=lines)


@pytest.mark.parametrize('box', [(0, 0, 0, 1, 1), (1, 2, 0, 1, 1),
                                 (1, 0, 2, 1, 1)])
def test_box_is_on_a_real_page_and_not_inverted(box: Any) -> None:
    with pytest.raises(ValueError):
        Box(*box)


@pytest.mark.parametrize('confidence', [-0.5, 1.5])
def test_provenance_confidence_is_a_probability(confidence: float) -> None:
    with pytest.raises(ValueError):
        _provenance(confidence=confidence)


def test_provenance_ppi_is_positive() -> None:
    with pytest.raises(ValueError):
        _provenance(min_ppi=0)


def test_kinds_are_the_plans_seven() -> None:
    # Plan §8.8 item 1: heading, paragraph, list item, table, figure,
    # caption, key couplet.
    assert {k.value for k in BlockKind} == {
        'heading', 'paragraph', 'list_item', 'table', 'figure',
        'caption', 'key_couplet'}


# ---------------------------------------------------------------------
# Section paths
# ---------------------------------------------------------------------

def test_section_paths_follow_heading_nesting() -> None:
    blocks = assign_section_paths([
        _block(text='before any heading'),
        _heading('Results', 1),
        _block(text='r'),
        _heading('Taxonomy', 2),
        _block(text='t'),
        _heading('Discussion', 1),
        _block(text='d'),
    ])
    assert [b.section_path for b in blocks] == [
        (),
        (),
        ('Results',),
        ('Results',),
        ('Results', 'Taxonomy'),
        (),
        ('Discussion',),
    ]


def test_section_paths_allow_skipped_levels() -> None:
    blocks = assign_section_paths([
        _heading('A', 1),
        _heading('C', 3),
        _block(text='under C'),
        _heading('B', 2),
        _block(text='under B'),
    ])
    assert [b.section_path for b in blocks] == [
        (), ('A',), ('A', 'C'), ('A',), ('A', 'B')]


def test_assign_section_paths_keeps_everything_else() -> None:
    doc = _document()
    again = assign_section_paths(doc.blocks)
    assert again == doc.blocks


# ---------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------

def test_assertions_for_a_layer_in_reading_order() -> None:
    doc = _document()
    assert doc.assertions_for('treatment') == [
        (1, Assertion('treatment', 'start', 'taxpub'))]
    assert doc.assertions_for('block-label') == [
        (1, Assertion('block-label', 'Nomenclature', 'jats-sec-type',
                      label_set='v4'))]
    assert doc.assertions_for('layout') == []


# ---------------------------------------------------------------------
# Serialization: the interchange format
# ---------------------------------------------------------------------

def test_round_trip_is_exact() -> None:
    doc = _document()
    assert Document.from_dict(doc.to_dict()) == doc


def test_round_trip_survives_json() -> None:
    # CouchDB stores JSON, so tuples come back as lists.
    doc = _document()
    data = json.loads(json.dumps(doc.to_dict(), ensure_ascii=False))
    assert Document.from_dict(data) == doc


def test_to_dict_is_tagged_with_the_schema() -> None:
    assert _document().to_dict()['schema'] == SCHEMA


def test_from_dict_refuses_another_schema() -> None:
    data = _document().to_dict()
    data['schema'] = 'document-model/3'
    with pytest.raises(ValueError, match='document-model/3'):
        Document.from_dict(data)


def test_from_dict_refuses_an_unknown_block_kind() -> None:
    data = _document().to_dict()
    data['blocks'][0]['kind'] = 'sidebar'
    with pytest.raises(ValueError):
        Document.from_dict(data)


def test_from_dict_refuses_an_unknown_source_kind() -> None:
    data = _document().to_dict()
    data['provenance']['source_kind'] = 'fax'
    with pytest.raises(ValueError):
        Document.from_dict(data)


def test_from_dict_validates_blocks() -> None:
    # Stored data gets the same checks as constructed data.
    data = _document().to_dict()
    data['blocks'][0]['level'] = None   # a heading with no level
    with pytest.raises(ValueError):
        Document.from_dict(data)


# ---------------------------------------------------------------------
# Markdown: a printing, not the interchange format
# ---------------------------------------------------------------------

def test_markdown_prints_each_kind() -> None:
    md = _document().to_markdown()
    assert md.split('\n\n') == [
        '# Taxonomy',
        'Amanita nova sp. nov.',
        '## Key to species',
        '1. Spores smooth ... 2',
        '- Holotype: NY 123',
        '| a | b |\n|---|---|\n| 1 | 2 |',
        '![Basidiospores]()',
        '*Fig. 1. Basidiospores. Bar = 10 µm.*',
    ]


def test_markdown_escapes_text_that_would_change_kind() -> None:
    # A paragraph starting with '#', '- ' or '2. ' must not print as a
    # heading or a list.
    doc = Document(
        doc_id='d',
        blocks=(_block(text='# not a heading'), _block(text='- not a list'),
                _block(text='2. not a list')),
        provenance=_provenance())
    assert doc.to_markdown().split('\n\n') == [
        '\\# not a heading', '\\- not a list', '2\\. not a list']


def _paragraph_markdown(text: str) -> str:
    return Document('d', (_block(text=text),), _provenance()).to_markdown()


@pytest.mark.parametrize('text, printed', [
    ('* not a list', '\\* not a list'),
    ('+ not a list', '\\+ not a list'),
    ('> not a quote', '\\> not a quote'),
    ('3) not a list', '3\\) not a list'),
    ('  - indented, still a list', '  \\- indented, still a list'),
    # Every line is checked, not just the first.
    ('Spores smooth.\n- not a list', 'Spores smooth.\n\\- not a list'),
])
def test_markdown_escapes_every_block_marker(text: str, printed: str) -> None:
    assert _paragraph_markdown(text) == printed


@pytest.mark.parametrize('text', [
    '-not a marker without a space',
    '*Amanita* in italics',
    'Spores 2.5–3 µm',
    '12.5 µm long',
    'see 2. below',
])
def test_markdown_leaves_ordinary_text_alone(text: str) -> None:
    # Mycological prose starts lines with measurements and italics; a
    # marker needs the space after it.
    assert _paragraph_markdown(text) == text


def test_markdown_of_an_empty_document_is_empty() -> None:
    assert Document('d', (), _provenance()).to_markdown() == ''


# ---------------------------------------------------------------------
# Page-only source spans (E6-1a-3, 2026-12-11): olmOCR gives a block's
# page but no box.
# ---------------------------------------------------------------------


def test_source_span_may_give_pages_only() -> None:
    span = SourceSpan(pages=(3,))
    assert span.pages == (3,)
    assert span.boxes == ()


@pytest.mark.parametrize('pages', [(0,), (3, 2), (2, 2)])
def test_pages_are_one_based_ascending_and_distinct(pages: Any) -> None:
    with pytest.raises(ValueError, match='page'):
        SourceSpan(pages=pages)


def test_round_trip_keeps_pages() -> None:
    span = SourceSpan(pages=(2, 3))
    doc = Document(doc_id='d', blocks=(_block(source=span),),
                   provenance=_provenance())
    data = doc.to_dict()
    assert data['blocks'][0]['source']['pages'] == [2, 3]
    assert Document.from_dict(json.loads(json.dumps(data))) == doc


def test_stored_span_without_pages_still_loads() -> None:
    data = _document().to_dict()
    for block in data['blocks']:
        block['source'].pop('pages', None)
    assert Document.from_dict(data) == _document()


# ---------------------------------------------------------------------
# Inline spans (E6-1b-1; docs/plans/jats-reader.md §3): plain text with
# character ranges that say what the source marked up
# ---------------------------------------------------------------------

NAME = 'Amanita muscaria grows under Betula.'


def _span(start: int, end: int, label: str = 'TaxonName',
          origin: str = 'taxpub', **kw: Any) -> InlineSpan:
    return InlineSpan(start=start, end=end, label=label, origin=origin, **kw)


def _spanned_document() -> Document:
    """Spans of every sort: nested, overlapping, with and without
    metadata, typography and not."""
    blocks = (
        _heading('Amanita muscaria', 1),
        _block(BlockKind.PARAGRAPH, NAME, spans=(
            _span(0, 16),
            _span(0, 7, 'TaxonName-part', metadata=(('rank', 'genus'),)),
            _span(0, 16, 'italic', 'jats'),
            _span(29, 35, 'TaxonName'),
            _span(29, 35, 'italic', 'jats'),
        )),
        _block(BlockKind.LIST_ITEM, 'Holotype: CBS 144700; GenBank MN123456',
               spans=(
                   _span(0, 8, 'bold', 'jats'),
                   _span(10, 20, 'Institution-code', 'taxpub',
                         metadata=(('content-type',
                                    'dwc:institutional_code'),)),
                   _span(30, 38, 'GenBank', 'taxpub',
                         metadata=(('href', 'MN123456'),)),
               )),
    )
    return Document(doc_id='doc-2', blocks=assign_section_paths(blocks),
                    provenance=_provenance(source_kind=SourceKind.JATS,
                                           engine='none',
                                           reader='jats', reader_version='1'))


def test_span_is_a_range_of_its_blocks_text() -> None:
    block = _block(text=NAME, spans=(_span(0, 16),))
    span = block.spans[0]
    assert block.text[span.start:span.end] == 'Amanita muscaria'


@pytest.mark.parametrize('start, end', [
    (-1, 3),          # before the text
    (3, 3),           # empty
    (5, 3),           # inverted
    (0, len(NAME) + 1),   # past the end
])
def test_span_must_fall_inside_its_text(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        _block(text=NAME, spans=(_span(start, end),))


def test_spans_may_nest_and_overlap() -> None:
    # Independent statements: a name inside italics, a part inside the
    # name, and a bold run crossing the italics are all allowed.
    block = _block(text=NAME, spans=(
        _span(0, 16, 'italic', 'jats'), _span(0, 16), _span(0, 7),
        _span(10, 22, 'bold', 'jats')))
    assert len(block.spans) == 4


def test_block_orders_spans_by_start_then_longer_first() -> None:
    block = _block(text=NAME, spans=(
        _span(29, 35), _span(0, 7), _span(0, 16)))
    assert [(s.start, s.end) for s in block.spans] == [
        (0, 16), (0, 7), (29, 35)]


def test_span_metadata_is_string_pairs_in_key_order() -> None:
    span = _span(0, 7, metadata=(('reg', 'Amanita'), ('rank', 'genus')))
    assert span.metadata == (('rank', 'genus'), ('reg', 'Amanita'))
    assert dict(span.metadata)['rank'] == 'genus'


@pytest.mark.parametrize('metadata', [
    (('rank', 'genus'), ('rank', 'species')),   # duplicate key
    (('rank', 3),),                              # not a string
])
def test_span_metadata_is_checked(metadata: Any) -> None:
    with pytest.raises(ValueError):
        _span(0, 7, metadata=metadata)


def test_blocks_with_spans_stay_hashable() -> None:
    for block in _spanned_document().blocks:
        hash(block)


def test_assign_section_paths_keeps_spans() -> None:
    doc = _spanned_document()
    assert doc.blocks[1].section_path == ('Amanita muscaria',)
    assert len(doc.blocks[1].spans) == 5


def test_spans_for_a_label_in_reading_order() -> None:
    doc = _spanned_document()
    assert [(i, s.start, s.end) for i, s in doc.spans_for('TaxonName')] == [
        (1, 0, 16), (1, 29, 35)]


# Storage --------------------------------------------------------------

def test_schema_is_version_2() -> None:
    assert SCHEMA == 'document-model/2'


def test_round_trip_with_spans_survives_json() -> None:
    doc = _spanned_document()
    data = json.loads(json.dumps(doc.to_dict(), ensure_ascii=False))
    assert Document.from_dict(data) == doc


def test_span_is_stored_with_metadata_as_an_object() -> None:
    spans = _spanned_document().to_dict()['blocks'][1]['spans']
    stored = next(s for s in spans if s['label'] == 'TaxonName-part')
    assert stored == {'start': 0, 'end': 7, 'label': 'TaxonName-part',
                      'origin': 'taxpub', 'metadata': {'rank': 'genus'}}


def test_version_1_records_still_load() -> None:
    # The structure store holds document-model/1 records with no spans.
    data = _document().to_dict()
    data['schema'] = 'document-model/1'
    for block in data['blocks']:
        block.pop('spans', None)
    assert Document.from_dict(data) == _document()


def test_from_dict_validates_spans() -> None:
    data = _spanned_document().to_dict()
    data['blocks'][1]['spans'][0]['end'] = len(NAME) + 1
    with pytest.raises(ValueError):
        Document.from_dict(data)


# Markdown: italic and bold print; nothing else does ---------------------

def test_markdown_prints_italic_and_bold() -> None:
    md = _spanned_document().to_markdown().split('\n\n')
    assert md[1] == '*Amanita muscaria* grows under *Betula*.'
    assert md[2] == '- **Holotype**: CBS 144700; GenBank MN123456'


def test_markdown_prints_typography_in_a_heading() -> None:
    block = _block(BlockKind.HEADING, 'Amanita muscaria', level=1,
                   spans=(_span(0, 16, 'italic', 'jats'),))
    assert _paragraph_markdown_of(block) == '# *Amanita muscaria*'


def test_markdown_prints_bold_italic_nested() -> None:
    block = _block(text=NAME, spans=(_span(0, 16, 'bold', 'jats'),
                                     _span(0, 7, 'italic', 'jats')))
    assert _paragraph_markdown_of(block) == (
        '***Amanita* muscaria** grows under Betula.')


def test_markdown_drops_a_typography_span_that_crosses_another() -> None:
    # Markdown can't express crossing emphasis; the later one is dropped.
    block = _block(text=NAME, spans=(_span(0, 16, 'italic', 'jats'),
                                     _span(8, 22, 'bold', 'jats')))
    assert _paragraph_markdown_of(block) == (
        '*Amanita muscaria* grows under Betula.')


def test_markdown_leaves_figures_captions_tables_and_keys_plain() -> None:
    # A caption already prints in italics, and table and key text is
    # printed as it stands.
    italic = (_span(8, 15, 'italic', 'jats'),)   # 'Amanita'
    for kind, text, printed in [
            (BlockKind.CAPTION, 'Fig. 1. Amanita', '*Fig. 1. Amanita*'),
            (BlockKind.FIGURE, 'Fig. 1. Amanita', '![Fig. 1. Amanita]()'),
            (BlockKind.TABLE, 'Fig. 1. Amanita', 'Fig. 1. Amanita'),
            (BlockKind.KEY_COUPLET, 'Fig. 1. Amanita', 'Fig. 1. Amanita')]:
        block = _block(kind, text, spans=italic)
        assert _paragraph_markdown_of(block) == printed


def _paragraph_markdown_of(block: Block) -> str:
    return Document(doc_id='d', blocks=(block,),
                    provenance=_provenance()).to_markdown()


# ---------------------------------------------------------------------
# GG-XML (GG-2, docs/plans/gg-xml-target.md §3.1): Plazi's reading of a
# treatment is its own source kind, and its blocks carry printed page
# numbers beside the physical pages (operator, 2026-12-16).
# ---------------------------------------------------------------------


def test_gg_xml_is_a_source_kind() -> None:
    assert SourceKind('gg_xml') is SourceKind.GG_XML


def test_source_span_keeps_printed_pages() -> None:
    span = SourceSpan(element='P1', printed_pages=('253', '254'))
    assert span.printed_pages == ('253', '254')


def test_printed_pages_default_to_none_known() -> None:
    assert SourceSpan(element='P1').printed_pages == ()


def test_printed_pages_alone_do_not_locate_a_block() -> None:
    """A printed page number names a page in the journal, not a place in
    the source, so it cannot stand in for boxes, lines, an element or
    pages."""
    with pytest.raises(ValueError, match='source span needs'):
        SourceSpan(printed_pages=('253',))


@pytest.mark.parametrize('printed', [('',), (' ',), (253,)])
def test_printed_pages_are_non_empty_strings(printed: Any) -> None:
    """Strings, because printed pages are not always numbers (xii,
    S12)."""
    with pytest.raises(ValueError, match='printed page'):
        SourceSpan(element='P1', printed_pages=printed)


def test_printed_pages_keep_roman_numerals() -> None:
    span = SourceSpan(element='P1', printed_pages=('xii', 'xiii'))
    assert span.printed_pages == ('xii', 'xiii')


def test_round_trip_keeps_printed_pages() -> None:
    span = SourceSpan(element='P1', pages=(29, 30),
                      printed_pages=('253', '254'))
    doc = Document(doc_id='d', blocks=(_block(source=span),),
                   provenance=_provenance())
    data = doc.to_dict()
    assert data['blocks'][0]['source']['printed_pages'] == ['253', '254']
    assert Document.from_dict(json.loads(json.dumps(data))) == doc


def test_stored_span_without_printed_pages_still_loads() -> None:
    data = _document().to_dict()
    for block in data['blocks']:
        block['source'].pop('printed_pages', None)
    loaded = Document.from_dict(data)
    assert loaded == _document()
    assert all(b.source.printed_pages == () for b in loaded.blocks)


def test_round_trip_keeps_the_gg_xml_source_kind() -> None:
    doc = Document(doc_id='d', blocks=(_block(),),
                   provenance=_provenance(source_kind=SourceKind.GG_XML))
    data = json.loads(json.dumps(doc.to_dict()))
    assert data['provenance']['source_kind'] == 'gg_xml'
    assert Document.from_dict(data) == doc


# ---------------------------------------------------------------------
# A span's SKOL label (E6-1b-3): ``label`` is the source's own; a span
# label set gives SKOL's (operator, 2026-12-16).
# ---------------------------------------------------------------------


class _Labeller:
    """Stands in for a span label set: maps by the stored label."""

    def __init__(self, labels: Dict[str, str]) -> None:
        self.labels = labels
        self.asked: list = []

    def label_for(self, span: InlineSpan) -> Optional[str]:
        self.asked.append(span)
        return self.labels.get(span.label)


@pytest.mark.xfail(strict=True, reason='E6-1b-3: label_in not yet')
def test_label_in_asks_the_span_label_set() -> None:
    span = InlineSpan(start=0, end=7, label='tp:taxon-name', origin='taxpub')
    labeller = _Labeller({'tp:taxon-name': 'TaxonName'})
    assert span.label_in(labeller) == 'TaxonName'
    assert labeller.asked == [span]
    assert span.label == 'tp:taxon-name'


@pytest.mark.xfail(strict=True, reason='E6-1b-3: label_in not yet')
def test_label_in_gives_none_for_an_unmapped_label() -> None:
    span = InlineSpan(start=0, end=4, label='xref', origin='jats')
    assert span.label_in(_Labeller({})) is None
