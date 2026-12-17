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
    hand = _hand('[@Notes —#Notes*]\n[@The spores are smaller than in '
                 'A. muscaria.#Description*]')
    result = transfer(hand, _document(
        'Notes — The spores are smaller than in A. muscaria.'))
    (block,) = result.blocks
    assert block.outcome == TWO_LABELS and block.label is None
    assert block.shares == (('Description', 0.8), ('Notes', 0.2))


def test_a_minor_second_label_below_ten_percent_still_labels() -> None:
    words = ' '.join(f'w{i}' for i in range(19))
    hand = _hand(f'[@{words}#Description*]\n[@tail#Notes*]')
    result = transfer(hand, _document(f'{words} tail'))
    assert _outcomes(result) == [(LABELLED, 'Description')]
    assert result.blocks[0].shares == (('Description', 0.95),
                                       ('Notes', 0.05))


def test_exactly_ninety_percent_labels_and_ten_percent_reviews() -> None:
    words = ' '.join(f'w{i}' for i in range(9))
    hand = _hand(f'[@{words}#Description*]\n[@tail#Notes*]')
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
    hand = _hand('[@Pileus red#Description*]\n'
                 '[@Stipe white, lost its closer\n'
                 '[@Spores 8 um#Description*]')
    result = transfer(hand, _document('Pileus red',
                                      'Stipe white, lost its closer',
                                      'Spores 8 um'))
    assert _outcomes(result) == [(LABELLED, 'Description'),
                                 (DAMAGED, None),
                                 (LABELLED, 'Description')]


def test_word_split_across_a_span_edge_goes_to_review() -> None:
    """Operator, 2026-12-17: a span edge inside a word is not a word
    edge; the block goes to review.  (hand-v2 has none.)"""
    hand = _hand('[@Pileus re#Description*][@d and convex#Notes*]')
    result = transfer(hand, _document('Pileus red and convex'))
    assert _outcomes(result) == [(DAMAGED, None)]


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
    hand = _hand('[@a b#Notes*]\n[@c d#Description*]')
    result = transfer(hand, _document('a b', 'c d'))
    assert [b.index for b in result.blocks] == [0, 1]


def test_empty_hand_file_and_document() -> None:
    result = transfer(_hand(''), _document())
    assert result.blocks == () and result.orphans == ()


@pytest.mark.parametrize('hand_text, block_text', [
    ('Volume 117, pp. 381\u2013404', 'Volume 117, pp. 381-404'),
    ('July\u2014September 2011', 'July-September 2011'),
    ('pp. 381-404', 'pp. 381\u2013404'),
])
def test_en_and_em_dashes_match_hyphens(hand_text: str,
                                        block_text: str) -> None:
    """Operator, 2026-12-17: en and em dashes match like hyphens."""
    result = transfer(_hand(f'[@{hand_text}#Misc-exposition*]'),
                      _document(block_text))
    assert _outcomes(result) == [(LABELLED, 'Misc-exposition')]
    assert result.blocks[0].aligned == 1.0


def test_second_pass_ignores_whitespace_inside_words() -> None:
    """Docling splits affiliation marks off names: ``Wyk 1* ,``."""
    hand = _hand('[@Marelize Van Wyk1*, Brenda D. Wingfield1#'
                 'Misc-exposition*]')
    result = transfer(hand, _document(
        'Marelize Van Wyk 1* , Brenda D. Wingfield 1'))
    assert _outcomes(result) == [(LABELLED, 'Misc-exposition')]
    assert result.blocks[0].aligned == 1.0


def test_second_pass_finds_blocks_the_reader_moved() -> None:
    """The reader put the DOI before the volume line, and the running
    head after the body; the first pass keeps document order."""
    hand = _hand('[@MYCOTAXON 117#Page-header*]\n'
                 '[@Volume 117, pp. 381-404#Misc-exposition*]\n'
                 '[@http://dx.doi.org/10.5248/117.381#Misc-exposition*]\n'
                 '[@Pileus red, stipe white, spores smooth and hyaline.'
                 '#Description*]')
    result = transfer(hand, _document(
        'http://dx.doi.org/10.5248/117.381',
        'Volume 117, pp. 381-404',
        'Pileus red, stipe white, spores smooth and hyaline.',
        'MYCOTAXON 117'))
    assert _outcomes(result) == [(LABELLED, 'Misc-exposition'),
                                 (LABELLED, 'Misc-exposition'),
                                 (LABELLED, 'Description'),
                                 (LABELLED, 'Page-header')]
    assert result.orphans == ()


def test_second_pass_uses_each_hand_word_once() -> None:
    """Text the first pass placed cannot label a second block."""
    hand = _hand('[@Pileus red and convex#Description*]')
    result = transfer(hand, _document('Pileus red and convex',
                                      'Pileus red and convex'))
    assert _outcomes(result) == [(LABELLED, 'Description'),
                                 (UNALIGNED, None)]
    assert result.blocks[1].aligned == 0.0


def test_second_pass_carries_problems() -> None:
    """A moved block touching a reader problem is still damaged."""
    hand = _hand('[@Stipe white, lost its closer\n'
                 '[@Pileus red and convex#Description*]')
    result = transfer(hand, _document('Pileus red and convex',
                                      'Stipe white, lost its closer'))
    assert _outcomes(result) == [(LABELLED, 'Description'),
                                 (DAMAGED, None)]


# ---------------------------------------------------------------------
# A table block's text is HTML (as the JATS and olmOCR readers write
# it); its words are its cells' words, and the tags are not words.
# ---------------------------------------------------------------------

def test_a_table_blocks_words_are_its_cells_words() -> None:
    table = Block(
        kind=BlockKind.TABLE,
        text=('<table><tr><th>Species</th><th>Worker</th></tr>'
              '<tr><td>Badhamia utricularis Berk.</td><td>Lister</td>'
              '</tr><tr><td>5 &amp; 6</td><td>x</td></tr></table>'),
        source=SourceSpan(pages=(1,)))
    document = Document(doc_id='d', blocks=(table,), provenance=Provenance(
        source_kind=SourceKind.SCAN, engine='olmocr', engine_version='0',
        reader='olmocr_reader', reader_version='2',
        recorded_at='2026-12-17T00:00:00Z'))
    hand = read_yedda('[@Species Worker#Table*]\n'
                      '[@Badhamia utricularis Berk. Lister#Table*]\n'
                      '[@5 & 6 x#Table*]', LABELS | {'Table'})
    result = transfer(hand, document)
    assert _outcomes(result) == [(LABELLED, 'Table')]
    assert result.blocks[0].aligned == 1.0


# ---------------------------------------------------------------------
# Order-free table pass (operator, 2026-12-17).  Hand text may read a
# table column by column where the OCR reads it row by row, so a
# table block still under MIN_ALIGNED after both ordered passes matches
# its cell words as a multiset against the free hand words between its
# aligned neighbours.  As with the second pass, the result is kept only
# when it reaches MIN_ALIGNED.  Only tables: prose keeps its order.
# ---------------------------------------------------------------------

_TABLE_PASS = pytest.mark.xfail(
    reason='order-free table pass: not yet implemented', strict=True)

TABLE_LABELS = LABELS | {'Table'}

# Row by row, as olmOCR reads it; "Smart" twice.
ROWS = ('<table><tr><th>Species</th><th>Worker</th></tr>'
        '<tr><td>Badhamia</td><td>Lister</td></tr>'
        '<tr><td>Fuligo</td><td>Smart</td></tr>'
        '<tr><td>Physarum</td><td>Smart</td></tr></table>')
# Column by column, as the hand text reads it.
COLUMNS = ('[@Species#Table*]\n[@Badhamia#Table*]\n[@Fuligo#Table*]\n'
           '[@Physarum#Table*]\n[@Worker#Table*]\n[@Lister#Table*]\n'
           '[@Smart#Table*]\n[@Smart#Table*]\n')


def _blocks(*blocks: Block) -> Document:
    return Document(doc_id='d', blocks=blocks, provenance=Provenance(
        source_kind=SourceKind.SCAN, engine='olmocr', engine_version='0',
        reader='olmocr_reader', reader_version='2',
        recorded_at='2026-12-17T00:00:00Z'))


def _paragraph(text: str) -> Block:
    return Block(kind=BlockKind.PARAGRAPH, text=text,
                 source=SourceSpan(pages=(1,)))


def _table(text: str) -> Block:
    return Block(kind=BlockKind.TABLE, text=text,
                 source=SourceSpan(pages=(1,)))


@_TABLE_PASS
def test_a_table_read_by_columns_aligns_with_one_read_by_rows() -> None:
    hand = read_yedda('[@Results follow here.#Misc-exposition*]\n'
                      + COLUMNS
                      + '[@Discussion comes next.#Misc-exposition*]',
                      TABLE_LABELS)
    result = transfer(hand, _blocks(_paragraph('Results follow here.'),
                                    _table(ROWS),
                                    _paragraph('Discussion comes next.')))
    assert _outcomes(result) == [(LABELLED, 'Misc-exposition'),
                                 (LABELLED, 'Table'),
                                 (LABELLED, 'Misc-exposition')]
    assert result.blocks[1].aligned == 1.0    # both "Smart"s count
    assert result.orphans == ()


@_TABLE_PASS
def test_a_table_at_the_document_edge_has_an_open_region() -> None:
    hand = read_yedda(COLUMNS + '[@Discussion comes next.#Notes*]',
                      TABLE_LABELS)
    result = transfer(hand, _blocks(_table(ROWS),
                                    _paragraph('Discussion comes next.')))
    assert _outcomes(result) == [(LABELLED, 'Table'), (LABELLED, 'Notes')]


@_TABLE_PASS
def test_the_table_pass_takes_no_words_outside_its_region() -> None:
    # The same words earlier in the hand text, in a span no block holds,
    # stay there: the table takes only words between its neighbours.
    hand = read_yedda('[@Lister Smart Smart Badhamia Fuligo#Notes*]\n'
                      '[@Results follow here.#Misc-exposition*]\n'
                      + COLUMNS
                      + '[@Discussion comes next.#Misc-exposition*]',
                      TABLE_LABELS)
    result = transfer(hand, _blocks(_paragraph('Results follow here.'),
                                    _table(ROWS),
                                    _paragraph('Discussion comes next.')))
    assert result.blocks[1].outcome == LABELLED
    assert result.blocks[1].shares == (('Table', 1.0),)
    assert [s.label for s in result.orphans] == ['Notes']


def test_prose_keeps_its_order() -> None:
    # A paragraph with its words reversed is not rescued by the table
    # pass: order matters outside tables.
    hand = read_yedda('[@Results follow here.#Misc-exposition*]\n'
                      '[@alpha beta gamma delta epsilon zeta#Notes*]\n'
                      '[@Discussion comes next.#Misc-exposition*]',
                      TABLE_LABELS)
    result = transfer(hand, _blocks(
        _paragraph('Results follow here.'),
        _paragraph('zeta epsilon delta gamma beta alpha'),
        _paragraph('Discussion comes next.')))
    assert result.blocks[1].outcome == UNALIGNED


def test_a_table_mostly_missing_from_the_hand_text_stays_unaligned() -> None:
    hand = read_yedda('[@Results follow here.#Misc-exposition*]\n'
                      '[@Species#Table*]\n[@Worker#Table*]\n'
                      '[@Discussion comes next.#Misc-exposition*]',
                      TABLE_LABELS)
    result = transfer(hand, _blocks(_paragraph('Results follow here.'),
                                    _table(ROWS),
                                    _paragraph('Discussion comes next.')))
    assert result.blocks[1].outcome == UNALIGNED
