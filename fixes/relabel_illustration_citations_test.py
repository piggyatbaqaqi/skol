"""Tests for fixes/relabel_illustration_citations.py (2026-12-20)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from relabel_illustration_citations import (  # type: ignore[import]  # noqa: E402,E501
    NOMENCLATURE,
    Retag,
    build_parser,
    is_illustration_citation,
    main,
    retag_citations,
)

PENDING = pytest.mark.xfail(strict=True, raises=NotImplementedError,
                            reason='fix not implemented yet')


def test_the_tag() -> None:
    assert NOMENCLATURE == 'Nomenclature'


# ---------------------------------------------------------------------
# is_illustration_citation
# ---------------------------------------------------------------------

# Openings from the hand files (2026-12-20).
@PENDING
@pytest.mark.parametrize('text', [
    'Icon.: Fig. 1C (ascospore-ontogeny). Further illustrations: MATZER',
    'Icon.: R. Heim, Fl. Iconogr. Champignons Congo 4 (1955) pl. 14',
    'Icon.: Fig.1 nostra.',
    'Illustration: Ellis (1976: 281, fig. 213 B).',
    'Illustration: Hou 2000: 8, Fig. 1.',
    'Illustrations: Kauffman, Agar. Mich. 2, pl. 23; Cooke, Illustr. pl. 883',
    'ILLUSTRATIONS: Rossman, et al. (1998: cover [Tulloss 6-16-95-0])',
    'Selected icons. Jamoni, Funghi Ambiente 47 (1988) between 16 and 17',
    'Selected icons: Cetto, Funghi Vero 5: pl. 1721. 1987',
    '  Icon.: Fig. 2A (ascospore-ontogeny).',
])
def test_citations(text: str) -> None:
    assert is_illustration_citation(text)


@PENDING
@pytest.mark.parametrize('text', [
    # A citation word elsewhere in the span is not where it opens.
    'Amanita nova Smith, sp. nov. Icon.: Fig. 1.',
    'Further illustrations: MATZER et al. (1994: 106, fig. 1A)',
    # Not the citation words.
    'Illustrated by the author.',
    'Illustrations of the type are lacking.',
    'Icones Fungorum Malayensium 3 (1990).',
    'Selected specimens examined: USA.',
    'Fig. 1. Spores.',
    '',
])
def test_not_citations(text: str) -> None:
    assert not is_illustration_citation(text)


# ---------------------------------------------------------------------
# retag_citations
# ---------------------------------------------------------------------

ANN = ('[@Amanita nova Smith, sp. nov.#Nomenclature*]\n'
       '\n'
       '[@Icon.: R. Heim, Fl. Iconogr.\n'
       'Champignons Congo 4 (1955) pl. 14.#Bibliography*]\n'
       '\n'
       '[@Selected icons. Jamoni, Funghi Ambiente 47#Figure-caption*]\n'
       '[@Illustration: Hou 2000: 8, Fig. 1.#Nomenclature*]\n'
       '[@Spores 8-10 µm.#Description*]\n')

RETAGGED = ('[@Amanita nova Smith, sp. nov.#Nomenclature*]\n'
            '\n'
            '[@Icon.: R. Heim, Fl. Iconogr.\n'
            'Champignons Congo 4 (1955) pl. 14.#Nomenclature*]\n'
            '\n'
            '[@Selected icons. Jamoni, Funghi Ambiente 47#Nomenclature*]\n'
            '[@Illustration: Hou 2000: 8, Fig. 1.#Nomenclature*]\n'
            '[@Spores 8-10 µm.#Description*]\n')


@PENDING
def test_retags_citations_only() -> None:
    retagged, retags = retag_citations(ANN)
    assert retagged == RETAGGED
    assert retags == [
        Retag(line=3, old='Bibliography',
              text='Icon.: R. Heim, Fl. Iconogr.\n'
                   'Champignons Congo 4 (1955) pl. 14.'),
        Retag(line=6, old='Figure-caption',
              text='Selected icons. Jamoni, Funghi Ambiente 47'),
    ]


@PENDING
def test_keeps_whitespace_inside_the_brackets() -> None:
    ann = '[@ Icon.: Fig. 2. #Notes*]'
    assert retag_citations(ann)[0] == '[@ Icon.: Fig. 2. #Nomenclature*]'


@PENDING
def test_leaves_a_file_without_citations_alone() -> None:
    ann = '[@Fig. 1. Spores.#Figure-caption*]\n'
    assert retag_citations(ann) == (ann, [])


@PENDING
def test_is_idempotent() -> None:
    retagged, _ = retag_citations(ANN)
    assert retag_citations(retagged) == (retagged, [])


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
                      'old_labels': {'Bibliography': 1,
                                     'Figure-caption': 1},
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
        ['t1', '3', 'Bibliography',
         'Icon.: R. Heim, Fl. Iconogr. Champignons Congo 4 (1955) pl. 14.'],
        ['t1', '6', 'Figure-caption',
         'Selected icons. Jamoni, Funghi Ambiente 47'],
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
