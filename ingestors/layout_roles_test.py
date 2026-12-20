"""Tests for ingestors/layout_roles.py (E6-2a)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Box,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.layout_agreement import ROLE_TAGS  # noqa: E402
from ingestors.layout_roles import (  # noqa: E402
    DOCLING_ROLE_TAGS,
    ENGINE_ROLE_ORIGIN,
    ENGINE_ROLE_TAGS,
    OLMOCR_ROLE_TAGS,
    ROLE_LABEL_SET,
    block_pages,
    engine_layout,
    first_page,
    is_masthead,
    role_tags_for,
)


def _block(text: str, kind: BlockKind = BlockKind.PARAGRAPH,
           role: Optional[str] = None,
           pages: Tuple[int, ...] = (1,)) -> Block:
    assertions = (() if role is None else
                  (Assertion(layer='layout', value=role,
                             origin='ocr-layout'),))
    return Block(kind=kind, text=text, source=SourceSpan(pages=pages),
                 assertions=assertions)


def _document(*blocks: Block, engine: str = 'docling') -> Document:
    return Document(
        doc_id='dev1', blocks=blocks,
        provenance=Provenance(
            source_kind=SourceKind.BORN_DIGITAL, engine=engine,
            engine_version='0', reader=f'{engine}_reader',
            reader_version='2', recorded_at='2026-12-19T00:00:00Z'))


def _ours(block: Block) -> Tuple[Assertion, ...]:
    return tuple(a for a in block.assertions
                 if a.origin == ENGINE_ROLE_ORIGIN)


# Role tables.

def test_docling_role_table() -> None:
    assert DOCLING_ROLE_TAGS == {
        'page_header': 'Page-header',
        'page_footer': 'Page-header',
        'caption': 'Figure-caption',
        'table': 'Table',
    }


def test_olmocr_role_table() -> None:
    assert OLMOCR_ROLE_TAGS == {'table': 'Table'}


def test_tables_by_engine() -> None:
    assert ENGINE_ROLE_TAGS == {'docling': DOCLING_ROLE_TAGS,
                                'olmocr': OLMOCR_ROLE_TAGS}


def test_document_index_is_unmapped_everywhere() -> None:
    """21 of Docling's 28 document_index blocks are keys (E6-2d)."""
    for table in (DOCLING_ROLE_TAGS, OLMOCR_ROLE_TAGS, ROLE_TAGS):
        assert 'document_index' not in table


def test_role_tables_name_only_hand_v2_layout_tags() -> None:
    from skol_classifier.label_set import load_label_set
    layout = load_label_set(ROLE_LABEL_SET).projections['layout'].members
    for table in (DOCLING_ROLE_TAGS, OLMOCR_ROLE_TAGS):
        assert set(table.values()) <= set(layout)


def test_role_tags_for_each_engine() -> None:
    assert role_tags_for('docling') == DOCLING_ROLE_TAGS
    assert role_tags_for('olmocr') == OLMOCR_ROLE_TAGS


def test_role_tags_for_an_unknown_engine_is_an_error() -> None:
    with pytest.raises(ValueError, match='jats'):
        role_tags_for('jats')


# The pass.

def test_a_docling_page_header_gets_a_layout_assertion() -> None:
    document = engine_layout(_document(
        _block('Mycotaxon 118', role='page_header')))
    assert _ours(document.blocks[0]) == (Assertion(
        layer='layout', value='Page-header', origin=ENGINE_ROLE_ORIGIN,
        label_set=ROLE_LABEL_SET),)


def test_roles_from_the_block_kind_are_mapped() -> None:
    document = engine_layout(_document(
        _block('Fig. 1. Spores', BlockKind.CAPTION),
        _block('<table>1</table>', BlockKind.TABLE)))
    assert [a.value for b in document.blocks for a in _ours(b)] == [
        'Figure-caption', 'Table']


def test_unmapped_roles_get_nothing() -> None:
    document = engine_layout(_document(
        _block('Amanita nova'),
        _block('1a. Spores small ..... 2', role='document_index')))
    assert [_ours(b) for b in document.blocks] == [(), ()]


def test_olmocr_documents_use_the_olmocr_table() -> None:
    document = engine_layout(_document(
        _block('Fig. 1. Spores', BlockKind.CAPTION),
        _block('<table>1</table>', BlockKind.TABLE), engine='olmocr'))
    assert [[a.value for a in _ours(b)] for b in document.blocks] == [
        [], ['Table']]


def test_an_explicit_table_overrides_the_engine() -> None:
    document = engine_layout(
        _document(_block('Mycotaxon 118', role='page_header')),
        role_tags={'page_header': 'Misc-exposition'})
    assert [a.value for a in _ours(document.blocks[0])] == [
        'Misc-exposition']


def test_other_assertions_and_the_text_are_kept() -> None:
    original = _block('Mycotaxon 118', role='page_header')
    document = engine_layout(_document(original))
    block = document.blocks[0]
    assert original.assertions[0] in block.assertions
    assert (block.text, block.kind, block.source) == (
        original.text, original.kind, original.source)


def test_the_pass_is_idempotent() -> None:
    once = engine_layout(_document(_block('Mycotaxon 118',
                                          role='page_header')))
    assert engine_layout(once) == once


def test_the_input_document_is_unchanged() -> None:
    document = _document(_block('Mycotaxon 118', role='page_header'))
    engine_layout(document)
    assert _ours(document.blocks[0]) == ()


def test_a_document_from_an_engine_without_a_table_is_an_error() -> None:
    with pytest.raises(ValueError):
        engine_layout(_document(_block('x'), engine='jats'))


# Masthead lines.

@pytest.mark.parametrize('text', [
    'ISSN (print) 0093-4666',
    'ISSN 0031-5850',
    '© 2012. Mycotaxon, Ltd.',
    'Copyright 1998 Rijksherbarium',
    '(c) 2005 The Mycological Society of Japan',
    'MYCOTAXON  ISSN (online) 2154-8889',
])
def test_masthead_lines_on_the_first_page(text: str) -> None:
    assert is_masthead(_block(text, pages=(3,)), first_page=3)


@pytest.mark.parametrize('text', [
    'Mycotaxon 118',
    'Volume 119, pp. 65–81',
    'Spores 1997–2005 µm',
    'Fig. 3. Basidia (c, d) and cystidia',
])
def test_other_first_page_lines_are_not_masthead(text: str) -> None:
    assert not is_masthead(_block(text), first_page=1)


def test_masthead_lines_are_only_on_the_first_page() -> None:
    assert not is_masthead(_block('ISSN 0031-5850', pages=(2,)),
                           first_page=1)


def test_first_page_is_the_lowest_page() -> None:
    assert first_page(_document(_block('a', pages=(5,)),
                                _block('b', pages=(4, 5)))) == 4


def test_first_page_defaults_to_one() -> None:
    block = Block(kind=BlockKind.PARAGRAPH, text='a',
                  source=SourceSpan(element='#/texts/0'))
    assert first_page(_document(block)) == 1


def _boxed(text: str, page: int) -> Block:
    """A block placed the way Docling places it: boxes, no pages."""
    return Block(kind=BlockKind.PARAGRAPH, text=text,
                 source=SourceSpan(boxes=(Box(page, 0, 0, 1, 1),),
                                   element='#/texts/0'))


def test_pages_come_from_boxes_too() -> None:
    assert block_pages(_boxed('a', 2)) == {2}
    assert first_page(_document(_boxed('a', 3), _boxed('b', 2))) == 2
    assert is_masthead(_boxed('ISSN 0031-5850', 2), first_page=2)
    assert not is_masthead(_boxed('ISSN 0031-5850', 3), first_page=2)
