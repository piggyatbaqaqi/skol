"""Tests for ingestors/layout_agreement.py (E6-2 measure first)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.label_store import text_digest  # noqa: E402
from ingestors.layout_agreement import (  # noqa: E402
    ROLE_TAGS,
    Comparison,
    compare,
    engine_role,
    merge,
    predicted_tag,
    scores,
)

XFAIL = pytest.mark.xfail(strict=True, raises=NotImplementedError,
                          reason='E6-2 agreement report not written')

TAGS = ('Page-header', 'Figure-caption', 'Table')


def _block(text: str, kind: BlockKind = BlockKind.PARAGRAPH,
           role: Optional[str] = None) -> Block:
    assertions = (() if role is None else
                  (Assertion(layer='layout', value=role,
                             origin='ocr-layout'),))
    return Block(kind=kind, text=text, source=SourceSpan(pages=(1,)),
                 assertions=assertions)


def _document(*blocks: Block) -> Document:
    return Document(
        doc_id='dev1', blocks=blocks,
        provenance=Provenance(
            source_kind=SourceKind.BORN_DIGITAL, engine='docling',
            engine_version='0', reader='docling_reader',
            reader_version='2', recorded_at='2026-12-19T00:00:00Z'))


def _labels(document: Document,
            *pairs: Tuple[int, str]) -> List[Dict[str, Any]]:
    return [{'block': index,
             'text_digest': text_digest(document.blocks[index].text),
             'label': label}
            for index, label in pairs]


@XFAIL
def test_engine_role_is_the_layout_assertion() -> None:
    assert engine_role(_block('Mycotaxon 118', role='page_header')) == (
        'page_header')


@XFAIL
def test_engine_role_falls_back_to_the_kind() -> None:
    assert engine_role(_block('Fig. 1.', BlockKind.CAPTION)) == 'caption'
    assert engine_role(_block('Spores')) == 'paragraph'


@XFAIL
def test_assertions_from_other_origins_are_not_roles() -> None:
    block = Block(kind=BlockKind.PARAGRAPH, text='x',
                  source=SourceSpan(pages=(1,)),
                  assertions=(Assertion(layer='layout', value='page_header',
                                        origin='hand-v2'),))
    assert engine_role(block) == 'paragraph'


@XFAIL
def test_predicted_tag_maps_roles_to_layout_tags() -> None:
    assert predicted_tag(_block('x', role='page_footer')) == 'Page-header'
    assert predicted_tag(_block('x', BlockKind.TABLE)) == 'Table'
    assert predicted_tag(_block('x')) is None
    assert predicted_tag(_block('x'), {'paragraph': 'Key'}) == 'Key'


def test_role_table_names_only_hand_v2_tags() -> None:
    from skol_classifier.label_set import load_label_set
    layout = load_label_set('hand-v2').projections['layout'].members
    assert set(ROLE_TAGS.values()) <= set(layout)


@XFAIL
def test_compare_counts_pairs_and_roles() -> None:
    doc = _document(_block('Mycotaxon 118', role='page_header'),
                    _block('Persoonia 12'),
                    _block('Amanita nova'),
                    _block('Fig. 1.', BlockKind.CAPTION))
    labels = _labels(doc, (0, 'Page-header'), (1, 'Page-header'),
                     (2, 'Nomenclature'), (3, 'Figure-caption'))
    result = compare(doc, labels, None, TAGS)
    assert not result.stale
    assert result.pairs == {('Page-header', 'Page-header'): 1,
                            ('Page-header', None): 1,
                            ('Nomenclature', None): 1,
                            ('Figure-caption', 'Figure-caption'): 1}
    assert result.roles[('Page-header', 'paragraph')] == 1


@XFAIL
def test_compare_takes_roles_from_another_source() -> None:
    doc = _document(_block('Mycotaxon 118', role='page_header'),
                    _block('Persoonia 12'))
    labels = _labels(doc, (0, 'Page-header'), (1, 'Page-header'))
    result = compare(doc, labels, None, TAGS,
                     roles=['paragraph', 'headnote'],
                     role_tags={'headnote': 'Page-header'})
    assert result.pairs == {('Page-header', None): 1,
                            ('Page-header', 'Page-header'): 1}
    assert result.roles[('Page-header', 'headnote')] == 1


@XFAIL
def test_compare_needs_one_role_per_block() -> None:
    doc = _document(_block('Mycotaxon 118'), _block('Persoonia 12'))
    with pytest.raises(ValueError):
        compare(doc, [], None, TAGS, roles=['paragraph'])


@XFAIL
def test_compare_lists_disagreements_on_measured_tags_only() -> None:
    doc = _document(_block('Persoonia 12'),
                    _block('Amanita nova', role='page_header'),
                    _block('Spores 5-7 um'))
    labels = _labels(doc, (0, 'Page-header'), (1, 'Nomenclature'),
                     (2, 'Description'))
    result = compare(doc, labels, None, TAGS)
    assert [(d['block'], d['hand'], d['role'])
            for d in result.disagreements] == [
        (0, 'Page-header', 'paragraph'), (1, 'Nomenclature', 'page_header')]
    assert result.disagreements[0]['text'] == 'Persoonia 12'


@XFAIL
def test_compare_counts_dropped_and_mixed_from_the_review_record() -> None:
    doc = _document(_block('Persoonia 12 Amanita nova'), _block('x'))
    review = {
        'blocks': [{'block': 0, 'outcome': 'two-labels',
                    'shares': [['Page-header', 0.5],
                               ['Nomenclature', 0.5]]}],
        'orphans': [{'start': 0, 'end': 9, 'label': 'Page-header',
                     'text': 'Mycotaxon'},
                    {'start': 20, 'end': 25, 'label': 'Table',
                     'text': '1 2 3'}],
    }
    result = compare(doc, _labels(doc, (1, 'Description')), review, TAGS)
    assert result.dropped == {'Page-header': 1, 'Table': 1}
    assert result.mixed == {'Page-header': 1, 'Nomenclature': 1}
    assert ('Page-header', None) not in result.pairs


@XFAIL
def test_a_changed_block_makes_the_document_stale() -> None:
    doc = _document(_block('Mycotaxon 118'))
    labels = [{'block': 0, 'text_digest': text_digest('Mycotaxon 117'),
               'label': 'Page-header'}]
    result = compare(doc, labels, None, TAGS)
    assert result.stale
    assert sum(result.pairs.values()) == 0


@XFAIL
def test_a_label_past_the_last_block_makes_the_document_stale() -> None:
    doc = _document(_block('Mycotaxon 118'))
    labels = [{'block': 3, 'text_digest': 'x', 'label': 'Page-header'}]
    assert compare(doc, labels, None, TAGS).stale


@XFAIL
def test_merge_adds_and_skips_stale() -> None:
    one = Comparison()
    one.pairs[('Table', 'Table')] = 2
    one.dropped['Table'] = 1
    two = Comparison()
    two.pairs[('Table', 'Table')] = 3
    stale = Comparison(stale=True)
    stale.pairs[('Table', 'Table')] = 100
    total = merge([one, two, stale])
    assert total.pairs == {('Table', 'Table'): 5}
    assert total.dropped == {'Table': 1}
    assert not total.stale


@XFAIL
def test_scores_precision_and_recall() -> None:
    c = Comparison()
    c.pairs.update({('Page-header', 'Page-header'): 8,
                    ('Page-header', None): 2,
                    ('Nomenclature', 'Page-header'): 2})
    c.roles.update({('Page-header', 'page_header'): 8,
                    ('Page-header', 'paragraph'): 1,
                    ('Page-header', 'section_header'): 1,
                    ('Nomenclature', 'page_header'): 2})
    c.dropped['Page-header'] = 4
    c.mixed['Page-header'] = 3
    s = scores(c, TAGS)['Page-header']
    assert (s['hand'], s['predicted'], s['agreed']) == (10, 10, 8)
    assert s['precision'] == pytest.approx(0.8)
    assert s['recall'] == pytest.approx(0.8)
    assert (s['dropped'], s['mixed']) == (4, 3)
    assert s['missed_as'] == [['paragraph', 1], ['section_header', 1]]


@XFAIL
def test_scores_are_none_when_undefined() -> None:
    c = Comparison()
    c.dropped['Page-header'] = 7
    s = scores(c, TAGS)['Page-header']
    assert (s['hand'], s['predicted'], s['agreed']) == (0, 0, 0)
    assert s['precision'] is None and s['recall'] is None
    assert s['dropped'] == 7
    assert set(scores(c, TAGS)) == set(TAGS)
