"""Tests for ingestors/label_store.py (E6-3b-3).

One record per document, origin, label-set version and layer; one
review record per document for the blocks the transfer could not
label.  A label names its block by index and by a digest of its text.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.hand_labels import read_yedda  # noqa: E402
from ingestors.hand_transfer import transfer  # noqa: E402
from ingestors.label_store import (  # noqa: E402
    CONFLICT,
    EDITED_AT,
    REPLACE,
    HAND_V2,
    LABEL_STORE_DB,
    REVIEW_LAYER,
    SKIP,
    WRITE,
    hand_records,
    layer_of,
    layers,
    plan_import,
    record_id,
    text_digest,
)
from skol_classifier.label_set import Projection, load_label_set  # noqa: E402

HAND = load_label_set('hand-v2')
DOCUMENT_RECORD: Dict[str, Any] = {
    '_id': 'dev1', 'route': 'docling', 'pdf_digest': 'pdf-sha',
    'provenance': {'reader': 'docling_reader', 'reader_version': '3'}}


def _document(*texts: str) -> Document:
    blocks = tuple(
        Block(kind=BlockKind.PARAGRAPH, text=text,
              source=SourceSpan(pages=(1,)))
        for text in texts)
    return Document(doc_id='dev1', blocks=blocks, provenance=Provenance(
        source_kind=SourceKind.BORN_DIGITAL, engine='docling',
        engine_version='0', reader='docling_reader', reader_version='3',
        recorded_at='2026-12-18T00:00:00Z'))


def _records(source: str, *texts: str,
             golden: bool = False) -> List[Dict[str, Any]]:
    document = _document(*texts)
    result = transfer(read_yedda(source, HAND.tags), document)
    return hand_records('dev1', document, DOCUMENT_RECORD, result,
                        label_set=HAND, training_id='train1',
                        source_digest='ann-sha', golden=golden,
                        recorded_at='2026-12-18T00:00:00Z')


def _by_layer(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r['layer']: r for r in records}


def test_store_name() -> None:
    assert LABEL_STORE_DB == 'skol_label_store'
    assert HAND_V2 == 'hand-v2'


def test_hand_v2_layers_are_its_projections_but_active() -> None:
    assert layers(HAND) == ['layout', 'treatment']


def test_each_hand_v2_tag_has_one_layer() -> None:
    assert layer_of(HAND, 'Page-header') == 'layout'
    assert layer_of(HAND, 'Nomenclature') == 'treatment'
    assert {layer_of(HAND, tag) for tag in HAND.tags} == {
        'layout', 'treatment'}


def test_a_tag_in_no_layer_is_an_error() -> None:
    with pytest.raises(ValueError, match='Holotype'):
        layer_of(HAND, 'Holotype')


def test_a_tag_in_two_layers_is_an_error() -> None:
    twice = dataclasses.replace(HAND, projections=dict(
        HAND.projections, extra=Projection(
            name='extra', members=('Nomenclature',),
            fallback='Nomenclature')))
    with pytest.raises(ValueError, match="'Nomenclature'"):
        layer_of(twice, 'Nomenclature')


def test_text_digest_is_stable_and_short() -> None:
    assert text_digest('Pileus red.') == text_digest('Pileus red.')
    assert text_digest('Pileus red.') != text_digest('Pileus red')
    assert len(text_digest('x')) == 16


def test_record_id() -> None:
    assert record_id('dev1', 'hand-v2', 'hand-v2', 'layout') == (
        'dev1:hand-v2:hand-v2:layout')


def test_one_record_per_layer_then_review() -> None:
    records = _records(
        '[@Mycotaxon 118#Page-header*]\n'
        '[@Amanita nova sp. nov.#Nomenclature*]',
        'Mycotaxon 118', 'Amanita nova sp. nov.')
    assert [r['layer'] for r in records] == [
        'layout', 'treatment', REVIEW_LAYER]
    assert [r['_id'] for r in records] == [
        'dev1:hand-v2:hand-v2:layout', 'dev1:hand-v2:hand-v2:treatment',
        'dev1:hand-v2:hand-v2:review']


def test_labels_go_to_their_layer_with_block_identity() -> None:
    layer = _by_layer(_records(
        '[@Mycotaxon 118#Page-header*]\n'
        '[@Amanita nova sp. nov.#Nomenclature*]',
        'Mycotaxon 118', 'Amanita nova sp. nov.'))
    assert layer['layout']['labels'] == [
        {'block': 0, 'text_digest': text_digest('Mycotaxon 118'),
         'label': 'Page-header'}]
    assert layer['treatment']['labels'] == [
        {'block': 1, 'text_digest': text_digest('Amanita nova sp. nov.'),
         'label': 'Nomenclature'}]


def test_every_record_carries_origin_and_provenance() -> None:
    for record in _records('[@Amanita nova#Nomenclature*]',
                           'Amanita nova', golden=True):
        assert record['origin'] == 'hand-v2'
        assert record['label_set'] == 'hand-v2'
        assert record['label_set_digest'] == HAND.digest
        assert record['ingest_id'] == 'dev1'
        assert record['training_id'] == 'train1'
        assert record['source_digest'] == 'ann-sha'
        assert record['document'] == {
            'pdf_digest': 'pdf-sha', 'route': 'docling',
            'reader': 'docling_reader', 'reader_version': '3'}
        assert record['golden'] is True
        assert record['recorded_at'] == '2026-12-18T00:00:00Z'


def test_a_layer_with_no_labels_still_gets_its_record() -> None:
    layer = _by_layer(_records('[@Amanita nova#Nomenclature*]',
                               'Amanita nova'))
    assert layer['layout']['labels'] == []


def test_blocks_to_review_go_to_the_review_record() -> None:
    review = _by_layer(_records(
        '[@Amanita nova#Nomenclature*] [@Pileus red, with white warts '
        'and a ring.#Description*]',
        'Amanita nova Pileus red, with white warts and a ring.',
        'Nothing like the hand text at all here'))[REVIEW_LAYER]
    outcomes = [(b['block'], b['outcome']) for b in review['blocks']]
    assert outcomes == [(0, 'two-labels'), (1, 'unaligned')]
    first = review['blocks'][0]
    assert first['text_digest'] == text_digest(
        'Amanita nova Pileus red, with white warts and a ring.')
    assert [label for label, _share in first['shares']] == [
        'Description', 'Nomenclature']
    assert 'labels' not in review


def test_review_record_lists_orphans_and_counts_page_markers() -> None:
    review = _by_layer(_records(
        '[@--- PDF Page 3 Label 3 ---#Page-header*]\n'
        '[@Amanita nova#Nomenclature*]\n'
        '[@Pileus red, with white warts.#Description*]',
        'Amanita nova'))[REVIEW_LAYER]
    assert review['orphans'] == [
        {'start': 40, 'end': 69, 'label': 'Description',
         'text': 'Pileus red, with white warts.'}]
    assert review['page_markers'] == 1


def test_plan_writes_a_new_record() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    assert plan_import(None, record) == WRITE


def test_plan_skips_the_same_source_on_the_same_document() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    stored = dict(record, _rev='1-a', labels=[{'edited': True}])
    assert plan_import(stored, record) == SKIP


def test_plan_refuses_a_changed_source_file() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    stored = dict(record, _rev='1-a', source_digest='older')
    assert plan_import(stored, record) == CONFLICT


def test_plan_refuses_a_changed_document() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    stored = dict(record, _rev='1-a',
                  document=dict(record['document'], reader_version='2'))
    assert plan_import(stored, record) == CONFLICT


XFAIL_REPLACE = pytest.mark.xfail(strict=True,
                                  reason='--replace not implemented')


@XFAIL_REPLACE
def test_replace_overwrites_a_changed_source_file() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    stored = dict(record, _rev='1-a', source_digest='older')
    assert plan_import(stored, record, replace=True) == REPLACE


@XFAIL_REPLACE
def test_replace_overwrites_a_changed_document() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    stored = dict(record, _rev='1-a',
                  document=dict(record['document'], reader_version='1'))
    assert plan_import(stored, record, replace=True) == REPLACE


def test_replace_never_overwrites_an_edited_record() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    stored = dict(record, _rev='1-a', source_digest='older',
                  **{EDITED_AT: '2026-12-20T00:00:00Z'})
    assert plan_import(stored, record, replace=True) == CONFLICT


def test_replace_still_writes_new_and_skips_unchanged() -> None:
    record = _records('[@Amanita nova#Nomenclature*]', 'Amanita nova')[0]
    assert plan_import(None, record, replace=True) == WRITE
    assert plan_import(dict(record, _rev='1-a'), record,
                       replace=True) == SKIP
