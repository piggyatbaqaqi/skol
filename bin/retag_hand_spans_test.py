"""Tests for bin/retag_hand_spans.py (Trello oivFyAuC)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import retag_hand_spans  # noqa: E402
from ingestors.hand_retag import RULES, RetagRule  # noqa: E402
from retag_hand_spans import build_parser, main  # noqa: E402

ANN = ('[@Icon.: R. Heim,\n'
       'pl. 14.#Notes*]\n'
       '[@EXPLANATION OF FIGURES#Misc-exposition*]\n')
RETAGGED = ('[@Icon.: R. Heim,\n'
            'pl. 14.#Nomenclature*]\n'
            '[@EXPLANATION OF FIGURES#Figure-caption*]\n')
CLEAN = '[@Spores 8-10 µm.#Description*]\n'


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('DRY_RUN', 'HAND_DIR', 'VERBOSITY'):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def hand(tmp_path: Path) -> Path:
    """Two hand files: t1 has a span for each rule, t2 has none."""
    root = tmp_path / 'hand'
    for tid, text in (('t1', ANN), ('t2', CLEAN)):
        (root / tid).mkdir(parents=True)
        _file(root, tid).write_bytes(text.encode('utf-8'))
    return root


def _file(root: Path, tid: str) -> Path:
    return root / tid / 'article.txt.ann'


def _read(root: Path, tid: str) -> str:
    return _file(root, tid).read_bytes().decode('utf-8')


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> Dict[str, Any]:
    assert main(list(argv)) == 0
    report: Dict[str, Any] = json.loads(capsys.readouterr().out)
    return report


def _refused(*argv: str) -> None:
    """``main`` stops with a usage error, as argparse does."""
    with pytest.raises(SystemExit) as stopped:
        main(list(argv))
    assert stopped.value.code == 2


# ---------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------

@pytest.mark.parametrize('argv', [
    ['--wirte'], ['--rule', 'legend-heading'], ['--rule']])
def test_parser_is_strict(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_help_describes_every_rule() -> None:
    text = build_parser().format_help()
    for rule in RULES:
        assert f'{rule.name} -> {rule.target}: {rule.description}' in text


# ---------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------

def test_default_is_a_dry_run_of_every_rule(
        hand: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(capsys, '--hand-dir', str(hand)) == {
        'files': 2, 'changed': 1, 'spans': 2,
        'rules': {'illustration-citations': {'Notes': 1},
                  'legend-headings': {'Misc-exposition': 1}},
        'written': False}
    assert _read(hand, 't1') == ANN


def test_one_rule(hand: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = _run(capsys, '--hand-dir', str(hand), '--write',
                  '--rule', 'legend-headings')
    assert report['rules'] == {'legend-headings': {'Misc-exposition': 1}}
    assert _read(hand, 't1') == ANN.replace('Misc-exposition',
                                            'Figure-caption')


def test_named_rules_run_in_table_order(
        hand: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Whatever the order on the command line, and once each."""
    report = _run(capsys, '--hand-dir', str(hand),
                  '--rule', 'legend-headings',
                  '--rule', 'illustration-citations',
                  '--rule', 'legend-headings')
    assert list(report['rules']) == ['illustration-citations',
                                     'legend-headings']


def test_write_rewrites_only_changed_files(
        hand: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = _file(hand, 't2').stat().st_mtime_ns
    report = _run(capsys, '--hand-dir', str(hand), '--write')
    assert report['written'] is True
    assert _read(hand, 't1') == RETAGGED
    assert _file(hand, 't2').stat().st_mtime_ns == before


def test_write_keeps_crlf_line_ends(
        hand: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _file(hand, 't1').write_bytes(ANN.replace('\n', '\r\n').encode('utf-8'))
    _run(capsys, '--hand-dir', str(hand), '--write')
    assert _read(hand, 't1') == RETAGGED.replace('\n', '\r\n')


def test_second_run_changes_nothing(
        hand: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A rule that finds nothing is still reported, as run."""
    _run(capsys, '--hand-dir', str(hand), '--write')
    assert _run(capsys, '--hand-dir', str(hand), '--write') == {
        'files': 2, 'changed': 0, 'spans': 0,
        'rules': {'illustration-citations': {}, 'legend-headings': {}},
        'written': True}


def test_review_lists_the_retagged_spans(
        hand: Path, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    review = tmp_path / 'review.tsv'
    _run(capsys, '--hand-dir', str(hand), '--review', str(review))
    with review.open(newline='', encoding='utf-8') as f:
        assert list(csv.reader(f, delimiter='\t')) == [
            ['training_id', 'line', 'rule', 'old_label', 'new_label',
             'text'],
            ['t1', '1', 'illustration-citations', 'Notes', 'Nomenclature',
             'Icon.: R. Heim, pl. 14.'],
            ['t1', '3', 'legend-headings', 'Misc-exposition',
             'Figure-caption', 'EXPLANATION OF FIGURES'],
        ]


# ---------------------------------------------------------------------
# --write against a dry run, and where the files are
# ---------------------------------------------------------------------

def test_write_with_dry_run_is_refused(hand: Path) -> None:
    _refused('--hand-dir', str(hand), '--write', '--dry-run')
    assert _read(hand, 't1') == ANN


def test_write_with_dry_run_in_the_environment_is_refused(
        hand: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DRY_RUN', '1')
    _refused('--hand-dir', str(hand), '--write')
    assert _read(hand, 't1') == ANN


def test_a_directory_without_hand_files_is_an_error(tmp_path: Path) -> None:
    """A mistyped --hand-dir must not read as "nothing to do"."""
    _refused('--hand-dir', str(tmp_path / 'nowhere'))


def test_hand_dir_from_the_environment(
        hand: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv('HAND_DIR', str(hand))
    assert _run(capsys)['files'] == 2


def test_cli_beats_the_environment(
        hand: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv('HAND_DIR', str(tmp_path / 'nowhere'))
    assert _run(capsys, '--hand-dir', str(hand))['files'] == 2


# ---------------------------------------------------------------------
# Labels outside hand-v2
# ---------------------------------------------------------------------

pending = pytest.mark.xfail(
    raises=(AssertionError, pytest.fail.Exception), strict=True,
    reason='the unknown-label refusal is not implemented')


@pytest.fixture
def unknown_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new last row in the table, whose target isn't in hand-v2."""
    rule = RetagRule(name='icones', description='', target='Icones',
                     matches=lambda text: text.startswith('Icon'))
    monkeypatch.setattr(retag_hand_spans, 'RULES', (*RULES, rule))


@pending
@pytest.mark.usefixtures('unknown_rule')
@pytest.mark.parametrize('argv', [
    [], ['--write'], ['--rule', 'icones', '--write'],
    # A bad table is refused even if the bad rule wouldn't run.
    ['--rule', 'legend-headings', '--write']])
def test_an_unknown_label_is_refused(
        argv: list[str], hand: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    """Dry run or not.  The message names the rule and the label, and
    says how a new label gets in."""
    _refused('--hand-dir', str(hand), *argv)
    error = capsys.readouterr().err
    assert 'icones: Icones' in error
    assert 'hand-v2' in error
    assert 'operator' in error
    assert _read(hand, 't1') == ANN


@pending
@pytest.mark.usefixtures('unknown_rule')
def test_labels_are_checked_before_any_file_is_read(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _refused('--hand-dir', str(tmp_path / 'nowhere'))
    assert 'icones: Icones' in capsys.readouterr().err


@pending
@pytest.mark.usefixtures('unknown_rule')
def test_a_refused_run_writes_no_review(
        hand: Path, tmp_path: Path) -> None:
    review = tmp_path / 'review.tsv'
    _refused('--hand-dir', str(hand), '--review', str(review))
    assert not review.exists()
