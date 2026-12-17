"""Tests for ingestors/hand_labels.py (E6-3b-1).

The reader turns a hand-labelled YEDDA file into plain text plus
labelled spans, and reports every piece of markup it cannot read as a
problem for review instead of guessing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.hand_labels import (  # noqa: E402
    MERGE_CONFLICT,
    MISSING_CLOSE,
    STRAY_CLOSE,
    UNCLOSED,
    UNLABELLED,
    HandFile,
    HandSpan,
    Problem,
    UnknownLabelError,
    read_yedda,
)

LABELS = frozenset({'Nomenclature', 'Description', 'Misc-exposition',
                    'Page-header'})


def _labelled(result: HandFile) -> list:
    return [(result.text[s.start:s.end], s.label) for s in result.spans]


def test_spans_become_offsets_into_plain_text() -> None:
    source = ('[@Amanita muscaria#Nomenclature*]\n\n'
              '[@Pileus red,\nwith warts.#Description*]\n')
    result = read_yedda(source, LABELS)
    assert result.text == 'Amanita muscaria\n\nPileus red,\nwith warts.\n'
    assert result.spans == (HandSpan(0, 16, 'Nomenclature'),
                            HandSpan(18, 41, 'Description'))
    assert result.problems == ()


def test_span_text_is_kept_verbatim() -> None:
    """Inner whitespace, brackets and hashes are text, not markup."""
    source = '[@  Fig. [1] #2 —  a\tb #Misc-exposition*]'
    result = read_yedda(source, LABELS)
    assert _labelled(result) == [('  Fig. [1] #2 —  a\tb ',
                                  'Misc-exposition')]


def test_whitespace_between_spans_is_not_a_problem() -> None:
    source = '[@A#Page-header*]\n \n\t[@B#Description*]'
    result = read_yedda(source, LABELS)
    assert _labelled(result) == [('A', 'Page-header'), ('B', 'Description')]
    assert result.problems == ()


def test_text_outside_spans_is_kept_and_reported() -> None:
    source = 'stray words\n[@A#Description*]'
    result = read_yedda(source, LABELS)
    assert result.text == 'stray words\nA'
    assert _labelled(result) == [('A', 'Description')]
    assert result.problems == (Problem(UNLABELLED, 0, 11),)


def test_unknown_labels_are_all_collected_then_fatal() -> None:
    """Every unknown label in the document is reported, with its source
    line, in one error raised after the whole file is read."""
    source = ('[@A#Description*]\n'
              '[@B#Holotype*]\n'
              '[@C#Nomenclature*]\n'
              '[@D\nE#Comment*]\n')
    with pytest.raises(UnknownLabelError) as caught:
        read_yedda(source, LABELS)
    assert caught.value.labels == ((2, 'Holotype'), (5, 'Comment'))
    assert 'line 2: Holotype' in str(caught.value)


def test_opener_inside_open_span_means_its_closer_is_missing() -> None:
    """hand-v2's 17 cases: an author line or reference lost its closer.
    The open span becomes a problem; the next span reads normally."""
    source = ('[@A#Description*]'
              '[@Chen & Guo1*\n\n'
              '[@1 Institute#Misc-exposition*]'
              '[@E#Description*]')
    result = read_yedda(source, LABELS)
    assert result.text == 'AChen & Guo1*\n\n1 InstituteE'
    assert _labelled(result) == [('A', 'Description'),
                                 ('1 Institute', 'Misc-exposition'),
                                 ('E', 'Description')]
    assert result.problems == (Problem(MISSING_CLOSE, 1, 13),)


def test_unclosed_span_runs_to_the_end_as_a_problem() -> None:
    source = '[@A#Description*][@B and the rest'
    result = read_yedda(source, LABELS)
    assert result.text == 'AB and the rest'
    assert _labelled(result) == [('A', 'Description')]
    assert result.problems == (Problem(UNCLOSED, 1, 15),)


def test_closer_without_opener_is_a_problem() -> None:
    source = '[@A#Description*] tail#Description*]'
    result = read_yedda(source, LABELS)
    assert result.text == 'A tail'
    assert _labelled(result) == [('A', 'Description')]
    assert (Problem(STRAY_CLOSE, 6, 6, 'Description')
            in result.problems)


def test_empty_file() -> None:
    assert read_yedda('', LABELS) == HandFile('', (), ())


def test_hand_v2_labels_are_accepted() -> None:
    from skol_classifier.label_set import load_label_set
    tags = load_label_set('hand-v2').tags
    source = ''.join(f'[@x#{tag}*]' for tag in tags)
    result = read_yedda(source, tags)
    assert [s.label for s in result.spans] == list(tags)
    assert result.problems == ()


_XFAIL_CONFLICT = pytest.mark.xfail(
    strict=True, reason='merge-conflict detection not implemented yet')


@_XFAIL_CONFLICT
def test_merge_conflict_region_is_a_problem() -> None:
    """As in 78a6d38b…: the conflict straddles a span's edge."""
    source = ('[@A#Description*]\n'
              '<<<<<<< annotation\n'
              '[@B old\n'
              '=======\n'
              'B new\n'
              '>>>>>>> new_ocr tail#Description*]\n'
              '[@C#Description*]')
    result = read_yedda(source, LABELS)
    start = result.text.index('<<<<<<<')
    end = result.text.index('tail') + len('tail')
    assert Problem(MERGE_CONFLICT, start, end) in result.problems
    assert ('A', 'Description') in _labelled(result)
    assert ('C', 'Description') in _labelled(result)


@_XFAIL_CONFLICT
@pytest.mark.parametrize('marker', ['<<<<<<< ours', '>>>>>>> theirs'])
def test_unpaired_conflict_marker_is_a_problem(marker: str) -> None:
    source = f'[@A\n{marker}\nB#Description*]'
    result = read_yedda(source, LABELS)
    start = result.text.index(marker)
    assert result.problems == (
        Problem(MERGE_CONFLICT, start, start + len(marker)),)


def test_lone_equals_line_and_mid_line_markers_are_text() -> None:
    source = '[@Table\n=======\nrow a <<<<<<< b >>>>>>> c#Description*]'
    result = read_yedda(source, LABELS)
    assert result.problems == ()
