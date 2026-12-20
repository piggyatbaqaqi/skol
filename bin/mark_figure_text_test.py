"""Tests for bin/mark_figure_text.py (Figure-text, 2026-12-20)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mark_figure_text  # noqa: E402

PENDING = pytest.mark.xfail(strict=True, raises=NotImplementedError,
                            reason='mark_figure_text not implemented yet')

NOISY = ('[@Mycotaxon 118#Page-header*]\n'
         '[@QUQO\nu)\n\nFig. 1. Spores of Amanita nova.#Figure-caption*]\n')
MARKED = ('[@Mycotaxon 118#Page-header*]\n'
          '[@QUQO\nu)#Figure-text*]\n\n'
          '[@Fig. 1. Spores of Amanita nova.#Figure-caption*]\n')
CLEAN = '[@Fig. 2. Basidia.#Figure-caption*]\n'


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
    code = mark_figure_text.main(list(argv))
    out, _ = capsys.readouterr()
    return code, json.loads(out)


def _read(hand: Path, tid: str) -> str:
    return (hand / tid / 'article.txt.ann').read_text()


def test_parser_is_strict() -> None:
    with pytest.raises(SystemExit):
        mark_figure_text.build_parser().parse_args(['--wirte'])


@PENDING
def test_default_is_a_dry_run(tmp_path: Path,
                              capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=NOISY, t2=CLEAN)
    code, report = _run('--hand-dir', str(hand), capsys=capsys)
    assert code == 0
    assert report == {'files': 2, 'changed': 1, 'spans': 1,
                      'written': False}
    assert _read(hand, 't1') == NOISY


@PENDING
def test_write_rewrites_only_changed_files(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=NOISY, t2=CLEAN)
    before = (hand / 't2' / 'article.txt.ann').stat().st_mtime_ns
    _, report = _run('--hand-dir', str(hand), '--write', capsys=capsys)
    assert report['written'] is True
    assert _read(hand, 't1') == MARKED
    assert _read(hand, 't2') == CLEAN
    assert (hand / 't2' / 'article.txt.ann').stat().st_mtime_ns == before


@PENDING
def test_second_run_changes_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=NOISY)
    _run('--hand-dir', str(hand), '--write', capsys=capsys)
    _, report = _run('--hand-dir', str(hand), '--write', capsys=capsys)
    assert (report['changed'], report['spans']) == (0, 0)
    assert _read(hand, 't1') == MARKED


@PENDING
def test_review_lists_the_new_spans(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """One row per new span: its file, the line it starts on in the
    rewritten file, and its text on one line.  A dry run's line
    numbers are where --write would put the span."""
    hand = _hand_dir(tmp_path, t1=NOISY, t2=CLEAN)
    review = tmp_path / 'review.tsv'
    _run('--hand-dir', str(hand), '--review', str(review), capsys=capsys)
    with review.open(newline='') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    assert rows == [['training_id', 'line', 'text'],
                    ['t1', '2', 'QUQO u)']]
    assert MARKED.split('\n')[1].startswith('[@QUQO')


@PENDING
def test_hand_dir_from_the_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=NOISY)
    monkeypatch.setenv('HAND_DIR', str(hand))
    _, report = _run(capsys=capsys)
    assert report['files'] == 1


@PENDING
def test_cli_beats_the_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=NOISY, t2=CLEAN)
    monkeypatch.setenv('HAND_DIR', str(tmp_path / 'nowhere'))
    _, report = _run('--hand-dir', str(hand), capsys=capsys)
    assert report['files'] == 2
