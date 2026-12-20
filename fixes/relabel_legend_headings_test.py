"""Tests for fixes/relabel_legend_headings.py (2026-12-20)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from relabel_legend_headings import (  # type: ignore[import]  # noqa: E402
    FIGURE_CAPTION,
    Retag,
    build_parser,
    main,
    retag_legend_headings,
)

PENDING = pytest.mark.xfail(strict=True, raises=NotImplementedError,
                            reason='fix not implemented yet')


def test_the_tag() -> None:
    assert FIGURE_CAPTION == 'Figure-caption'


ANN = ('[@EXPLANATION OF FIGURES#Misc-exposition*]\n'
       '\n'
       '[@Fig. 1. Spores of Amanita nova.#Figure-caption*]\n'
       '[@Legends to Figures 1-25, 41—48#Misc-exposition*]\n'
       '[@FIGURE LEGENDS#Figure-caption*]\n'
       '[@Explanation of the figures follows below.#Misc-exposition*]\n')

RETAGGED = ('[@EXPLANATION OF FIGURES#Figure-caption*]\n'
            '\n'
            '[@Fig. 1. Spores of Amanita nova.#Figure-caption*]\n'
            '[@Legends to Figures 1-25, 41—48#Figure-caption*]\n'
            '[@FIGURE LEGENDS#Figure-caption*]\n'
            '[@Explanation of the figures follows below.'
            '#Misc-exposition*]\n')


@PENDING
def test_retags_legend_headings_only() -> None:
    """Headings that are already captions, other captions, and prose
    that starts like a heading are left alone."""
    retagged, retags = retag_legend_headings(ANN)
    assert retagged == RETAGGED
    assert retags == [
        Retag(line=1, old='Misc-exposition', text='EXPLANATION OF FIGURES'),
        Retag(line=4, old='Misc-exposition',
              text='Legends to Figures 1-25, 41—48'),
    ]


@PENDING
def test_keeps_whitespace_inside_the_brackets() -> None:
    ann = '[@ EXPLANATION OF FIGURES * #Misc-exposition*]'
    assert retag_legend_headings(ann)[0] == (
        '[@ EXPLANATION OF FIGURES * #Figure-caption*]')


@PENDING
def test_any_old_label_is_retagged() -> None:
    ann = '[@FIGURE LEGENDS#Page-header*]\n'
    assert retag_legend_headings(ann) == (
        '[@FIGURE LEGENDS#Figure-caption*]\n',
        [Retag(line=1, old='Page-header', text='FIGURE LEGENDS')])


@PENDING
def test_leaves_a_file_without_headings_alone() -> None:
    ann = '[@Fig. 1. Spores.#Figure-caption*]\n'
    assert retag_legend_headings(ann) == (ann, [])


@PENDING
def test_is_idempotent() -> None:
    retagged, _ = retag_legend_headings(ANN)
    assert retag_legend_headings(retagged) == (retagged, [])


# ---------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------

CLEAN = '[@Spores 8-10 µm.#Description*]\n'


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('DRY_RUN', 'HAND_DIR', 'VERBOSITY'):
        monkeypatch.delenv(name, raising=False)


def _hand_dir(tmp_path: Path, **files: str) -> Path:
    hand = tmp_path / 'hand'
    hand.mkdir()
    for tid, text in files.items():
        (hand / tid).mkdir()
        (hand / tid / 'article.txt.ann').write_text(text)
    return hand


def _run(*argv: str, capsys: pytest.CaptureFixture[str]
         ) -> Tuple[int, Dict[str, Any]]:
    code = main(list(argv))
    out, _ = capsys.readouterr()
    return code, json.loads(out)


def _read(hand: Path, tid: str) -> str:
    return (hand / tid / 'article.txt.ann').read_text()


def test_parser_is_strict() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--wirte'])


@PENDING
def test_default_is_a_dry_run(tmp_path: Path,
                              capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=ANN, t2=CLEAN)
    code, report = _run('--hand-dir', str(hand), capsys=capsys)
    assert code == 0
    assert report == {'files': 2, 'changed': 1, 'spans': 2,
                      'old_labels': {'Misc-exposition': 2},
                      'written': False}
    assert _read(hand, 't1') == ANN


@PENDING
def test_write_rewrites_only_changed_files(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=ANN, t2=CLEAN)
    before = (hand / 't2' / 'article.txt.ann').stat().st_mtime_ns
    _, report = _run('--hand-dir', str(hand), '--write', capsys=capsys)
    assert report['written'] is True
    assert _read(hand, 't1') == RETAGGED
    assert (hand / 't2' / 'article.txt.ann').stat().st_mtime_ns == before


@PENDING
def test_second_run_changes_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=ANN)
    _run('--hand-dir', str(hand), '--write', capsys=capsys)
    _, report = _run('--hand-dir', str(hand), '--write', capsys=capsys)
    assert (report['changed'], report['spans']) == (0, 0)


@PENDING
def test_review_lists_the_retagged_spans(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=ANN)
    review = tmp_path / 'review.tsv'
    _run('--hand-dir', str(hand), '--review', str(review), capsys=capsys)
    with review.open(newline='') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    assert rows == [
        ['training_id', 'line', 'old_label', 'text'],
        ['t1', '1', 'Misc-exposition', 'EXPLANATION OF FIGURES'],
        ['t1', '4', 'Misc-exposition', 'Legends to Figures 1-25, 41—48'],
    ]


@PENDING
def test_hand_dir_from_the_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=ANN)
    monkeypatch.setenv('HAND_DIR', str(hand))
    _, report = _run(capsys=capsys)
    assert report['files'] == 1


@PENDING
def test_cli_beats_the_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=ANN, t2=CLEAN)
    monkeypatch.setenv('HAND_DIR', str(tmp_path / 'nowhere'))
    _, report = _run('--hand-dir', str(hand), capsys=capsys)
    assert report['files'] == 2
