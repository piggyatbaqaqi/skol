"""Tests for ingestors/hand_transfer.py (E6-3b-2).

Hand labels reach the document model's blocks by word alignment.
Thresholds (operator, 2026-12-17): a block is labelled when one label
holds >= 90 % of its matched words and no other holds >= 10 %; under
80 % of its words matched sends it to review; so does any overlap with
a reader problem.  Homeless page-marker spans are reported apart from
other orphans.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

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
from ingestors.hand_labels import (  # noqa: E402
    HandFile,
    HandSpan,
    read_yedda,
)
from ingestors.hand_transfer import (  # noqa: E402
    DAMAGED,
    LABELLED,
    NO_TEXT,
    TWO_LABELS,
    UNALIGNED,
    transfer,
)

pytestmark = pytest.mark.xfail(
    strict=True, reason='E6-3b-2: transfer not implemented yet')

LABELS = frozenset({'Nomenclature', 'Description', 'Notes',
                    'Page-header', 'Index', 'Misc-exposition'})


def _document(*texts: str) -> Document:
    blocks = tuple(
        Block(kind=BlockKind.PARAGRAPH, text=text,
              source=SourceSpan(pages=(1,)))
        for text in texts)
    return Document(doc_id='d', blocks=blocks, provenance=Provenance(
        source_kind=SourceKind.BORN_DIGITAL, engine='docling',
        engine_version='0', reader='docling_reader', reader_version='1',
        recorded_at='2026-12-17T00:00:00Z'))


def _hand(source: str) -> HandFile:
    return read_yedda(source, LABELS)


def _outcomes(result) -> List[tuple]:  # type: ignore[no-untyped-def]
    return [(b.outcome, b.label) for b in result.blocks]


def test_each_block_takes_its_spans_label() -> None:
    hand = _hand('[@Amanita nova sp. nov.#Nomenclature*]\n'
                 '[@Pileus red,\nwith white warts.#Description*]')
    result = transfer(hand, _document('Amanita nova sp. nov.',
                                      'Pileus red, with white warts.'))
    assert _outcomes(result) == [(LABELLED, 'Nomenclature'),
                                 (LABELLED, 'Description')]
    assert result.blocks[1].shares == (('Description', 1.0),)
    assert result.blocks[1].aligned == 1.0
    assert result.orphans == () and result.page_markers == ()


@pytest.mark.parametrize('hand_text, block_text', [
    # Line-end hyphen in the hand file; the reader joined the word...
    ('Hyphae proto-\nplasmic', 'Hyphae protoplasmic'),
    # ...or kept the hyphen, as a reader may for a real compound.
    ('Hyphae proto-\nplasmic', 'Hyphae proto-plasmic'),
    # Line-end hyphen in the block text, either form in the hand file.
    ('Hyphae protoplasmic', 'Hyphae proto-\nplasmic'),
    ('Hyphae proto-plasmic', 'Hyphae proto-\nplasmic'),
])
def test_line_end_hyphenation_matches_joined_or_hyphenated(
        hand_text: str, block_text: str) -> None:
    """Which form is right is the reader's business; alignment accepts
    both rather than guess (operator, 2026-12-17)."""
    hand = _hand(f'[@{hand_text}#Description*]')
    result = transfer(hand, _document(block_text))
    assert _outcomes(result) == [(LABELLED, 'Description')]
    assert result.blocks[0].aligned == 1.0


def test_hyphenated_words_across_blocks() -> None:
    hand = _hand('[@clamp con-\nnections present#Description*]')
    result = transfer(hand, _document('clamp', 'connections present'))
    assert _outcomes(result) == [(LABELLED, 'Description')] * 2


def test_block_with_two_labels_goes_to_review() -> None:
    """A run-in head: the new reader joined two hand spans."""
    hand = _hand('[@Notes —#Notes*][@The spores are smaller than in '
                 'A. muscaria.#Description*]')
    result = transfer(hand, _document(
        'Notes — The spores are smaller than in A. muscaria.'))
    (block,) = result.blocks
    assert block.outcome == TWO_LABELS and block.label is None
    assert block.shares == (('Description', 0.8), ('Notes', 0.2))


def test_a_minor_second_label_below_ten_percent_still_labels() -> None:
    words = ' '.join(f'w{i}' for i in range(19))
    hand = _hand(f'[@{words}#Description*][@tail#Notes*]')
    result = transfer(hand, _document(f'{words} tail'))
    assert _outcomes(result) == [(LABELLED, 'Description')]
    assert result.blocks[0].shares == (('Description', 0.95),
                                       ('Notes', 0.05))


def test_exactly_ninety_percent_labels_and_ten_percent_reviews() -> None:
    words = ' '.join(f'w{i}' for i in range(9))
    hand = _hand(f'[@{words}#Description*][@tail#Notes*]')
    result = transfer(hand, _document(f'{words} tail'))
    assert _outcomes(result) == [(TWO_LABELS, None)]


def test_poorly_aligned_block_goes_to_review() -> None:
    hand = _hand('[@one two three four five six seven omega'
                 '#Description*]')
    result = transfer(hand, _document(
        'one two three four five six seven',
        'alpha beta gamma delta omega'))
    assert _outcomes(result)[0] == (LABELLED, 'Description')
    second = result.blocks[1]
    assert second.outcome == UNALIGNED and second.aligned == 0.2


def test_exactly_eighty_percent_aligned_passes() -> None:
    hand = _hand('[@one two three four#Description*]')
    result = transfer(hand, _document('one two three four extra'))
    assert _outcomes(result) == [(LABELLED, 'Description')]
    assert result.blocks[0].aligned == 0.8


def test_block_touching_a_reader_problem_goes_to_review() -> None:
    hand = _hand('[@Pileus red#Description*]'
                 '[@Stipe white, lost its closer\n'
                 '[@Spores 8 um#Description*]')
    result = transfer(hand, _document('Pileus red',
                                      'Stipe white, lost its closer',
                                      'Spores 8 um'))
    assert _outcomes(result) == [(LABELLED, 'Description'),
                                 (DAMAGED, None),
                                 (LABELLED, 'Description')]


def test_block_without_words() -> None:
    hand = _hand('[@Pileus red#Description*]')
    result = transfer(hand, _document('Pileus red', '  '))
    assert _outcomes(result) == [(LABELLED, 'Description'),
                                 (NO_TEXT, None)]


def test_homeless_page_markers_are_reported_apart_from_orphans() -> None:
    hand = _hand('[@--- PDF Page 3 Label 117 ---#Page-header*]\n'
                 '[@MYCOTAXON 117#Page-header*]\n'
                 '[@Pileus red#Description*]')
    result = transfer(hand, _document('Pileus red'))
    assert _outcomes(result) == [(LABELLED, 'Description')]
    assert result.page_markers == (HandSpan(0, 28, 'Page-header'),)
    assert result.orphans == (HandSpan(29, 42, 'Page-header'),)


def test_marker_inside_a_span_is_left_out_of_the_alignment() -> None:
    """Markers sometimes sit inside an Index or Table span."""
    hand = _hand('[@Agaricus 12\n--- PDF Page 4 Label 118 ---\n'
                 'Amanita 15#Index*]')
    result = transfer(hand, _document('Agaricus 12', 'Amanita 15'))
    assert _outcomes(result) == [(LABELLED, 'Index')] * 2
    assert result.page_markers == () and result.orphans == ()


def test_partly_placed_span_is_not_an_orphan() -> None:
    hand = _hand('[@Pileus red, stipe white#Description*]')
    result = transfer(hand, _document('Pileus red,'))
    assert result.orphans == ()


def test_blocks_are_reported_in_order_with_their_index() -> None:
    hand = _hand('[@a b#Notes*][@c d#Description*]')
    result = transfer(hand, _document('a b', 'c d'))
    assert [b.index for b in result.blocks] == [0, 1]


def test_empty_hand_file_and_document() -> None:
    result = transfer(_hand(''), _document())
    assert result.blocks == () and result.orphans == ()
