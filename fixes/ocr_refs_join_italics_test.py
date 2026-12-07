"""Tests for fixes/ocr_refs_join_italics."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_refs_join_italics import (  # noqa: E402
    Change,
    emphasis_marks,
    ends_with_close,
    fix_file,
    is_structural,
    join_italic_runs,
    main,
    reference_files,
    starts_with_open,
    whole_run,
)

_todo = pytest.mark.xfail(
    raises=NotImplementedError, strict=True,
    reason='skeleton: implementation follows')


# --- emphasis_marks -------------------------------------------------

@_todo
def test_marks_plain_run() -> None:
    assert emphasis_marks('auf *Carduus* und') == [4, 12]


@_todo
def test_marks_ignore_escaped_asterisk() -> None:
    assert emphasis_marks(r'\* *Agaricus*') == [3, 12]


@_todo
def test_marks_ignore_bold_and_bold_italic() -> None:
    assert emphasis_marks('**Fig. 1.** ***Tuber*** x') == []


@_todo
def test_marks_ignore_super_and_subscripts() -> None:
    assert emphasis_marks('MIETTINEN¹^{*}, *A. b*') == [16, 21]
    assert emphasis_marks('P_{*} *c*') == [6, 8]


# --- is_structural --------------------------------------------------

@_todo
@pytest.mark.parametrize('line', [
    '', '   ', '<!-- page 12 -->', '{{head}}Sydowia', '{{caption}}Fig. 2',
    '# *Puccinia Carduorum*', '| *a* | b |',
])
@_todo
def test_structural(line: str) -> None:
    assert is_structural(line)


@_todo
@pytest.mark.parametrize('line', [
    '*Carduus*', 'bemerken. Ein Blatt', '1. Spores *large* 2',
])
@_todo
def test_not_structural(line: str) -> None:
    assert not is_structural(line)


# --- ends_with_close / starts_with_open / whole_run -----------------

@_todo
def test_ends_with_close() -> None:
    assert ends_with_close('Das Fazit ist: Die auf *Carduus*')
    assert ends_with_close('² *Kirochnaya 8–12,*')
    assert ends_with_close('*Hohen-*')
    assert not ends_with_close('auf *Carduus crispus* und')
    assert not ends_with_close('*Carduus crispus*,')
    # An odd mark at the end is an open span, already in the new form.
    assert not ends_with_close('auf *Carduus crispus und *Personata*')
    assert not ends_with_close(r'a footnote\*')


@_todo
def test_starts_with_open() -> None:
    assert starts_with_open('*crispus* lebende')
    assert starts_with_open('*191028 St.-Petersburg, Russia*')
    assert not starts_with_open('crispus* lebende')
    assert not starts_with_open('¹ *Finnish Museum*')
    assert not starts_with_open('***Tuber*** x')


@_todo
def test_whole_run() -> None:
    assert whole_run('*Agaricus campestris*')
    assert whole_run('*Hohen-*')
    assert not whole_run('*Carduus* VII, 6.')
    assert not whole_run('*A. b* and *C. d*')


# --- join_italic_runs -----------------------------------------------

@_todo
def test_join_simple_pair() -> None:
    text = ('Das Fazit: Die auf *Carduus*\n'
            '*crispus* lebende *Puccinia*\n')
    out, changes = join_italic_runs(text)
    assert out == ('Das Fazit: Die auf *Carduus\n'
                   'crispus* lebende *Puccinia*\n')
    assert changes == [Change(
        1, 'joined',
        ('Das Fazit: Die auf *Carduus*', '*crispus* lebende *Puccinia*'),
        ('Das Fazit: Die auf *Carduus', 'crispus* lebende *Puccinia*'))]


@_todo
def test_join_hyphenated_whole_runs() -> None:
    out, changes = join_italic_runs('*Hohen-*\n*buehelia repanda*\n')
    assert out == '*Hohen-\nbuehelia repanda*\n'
    assert [c.kind for c in changes] == ['joined']


@_todo
def test_join_punctuation_inside_run() -> None:
    out, _ = join_italic_runs('² *Kirochnaya 8–12,*\n'
                              '*191028 St.-Petersburg, Russia*\n')
    assert out == '² *Kirochnaya 8–12,\n191028 St.-Petersburg, Russia*\n'


@_todo
def test_join_chain_of_three() -> None:
    out, changes = join_italic_runs('von *Lepiota*\n'
                                    '*cristata var. exannulata*\n'
                                    '*Peck* und\n')
    assert out == 'von *Lepiota\ncristata var. exannulata\nPeck* und\n'
    assert [c.line for c in changes] == [1, 2]


@_todo
def test_skip_list_of_whole_runs() -> None:
    text = '*Agaricus campestris*\n*Boletus edulis*\n'
    out, changes = join_italic_runs(text)
    assert out == text
    assert changes == [Change(
        1, 'skipped',
        ('*Agaricus campestris*', '*Boletus edulis*'),
        ('*Agaricus campestris*', '*Boletus edulis*'))]


@_todo
@pytest.mark.parametrize('text', [
    'auf *Carduus*\n\n*crispus* lebende\n',          # paragraph break
    'auf *Carduus*\n<!-- page 13 -->\n*crispus* x\n',
    '# *Puccinia*\n# *Carduorum* Jacky\n',            # two heading lines
    'auf *Carduus*\n{{head}}*Sydowia*\n',
    'auf *Carduus*,\n*crispus* lebende\n',            # closes before ','
    'auf *Carduus\ncrispus* lebende\n',               # already one run
    r'auf \*' '\n' r'\*crispus' '\n',                 # escaped asterisks
])
@_todo
def test_left_alone(text: str) -> None:
    assert join_italic_runs(text) == (text, [])


@_todo
def test_idempotent() -> None:
    once, _ = join_italic_runs('a *b*\n*c* d\n*e-*\n*f*\n')
    assert join_italic_runs(once) == (once, [])


@_todo
def test_no_trailing_newline_kept() -> None:
    out, _ = join_italic_runs('a *b*\n*c* d')
    assert out == 'a *b\nc* d'


# --- fix_file / reference_files -------------------------------------

@_todo
def test_fix_file_dry_run_does_not_write(tmp_path: Path) -> None:
    f = tmp_path / 'x.md'
    f.write_text('a *b*\n*c* d\n', encoding='utf-8')
    changes = fix_file(f, apply=False)
    assert [c.kind for c in changes] == ['joined']
    assert f.read_text(encoding='utf-8') == 'a *b*\n*c* d\n'


@_todo
def test_fix_file_apply_writes(tmp_path: Path) -> None:
    f = tmp_path / 'x.md'
    f.write_text('a *b*\n*c* d\n', encoding='utf-8')
    fix_file(f, apply=True)
    assert f.read_text(encoding='utf-8') == 'a *b\nc* d\n'


@_todo
def test_fix_file_unchanged_file_untouched(tmp_path: Path) -> None:
    f = tmp_path / 'x.md'
    f.write_text('a *b* c\n', encoding='utf-8')
    mtime = f.stat().st_mtime_ns
    assert fix_file(f, apply=True) == []
    assert f.stat().st_mtime_ns == mtime


@_todo
def test_reference_files_include_frozen(tmp_path: Path) -> None:
    refs = tmp_path / 'refs'
    refs.mkdir()
    for name in ['b.md', 'a.claude.md', 'a.md', 'notes.txt']:
        (refs / name).write_text('x\n', encoding='utf-8')
    assert [p.name for p in reference_files(tmp_path)] == [
        'a.claude.md', 'a.md', 'b.md']


# --- main -----------------------------------------------------------

def _set(tmp_path: Path) -> Path:
    refs = tmp_path / 'refs'
    refs.mkdir()
    for name in ['s.md', 's.claude.md']:
        (refs / name).write_text('a *b*\n*c* d\n', encoding='utf-8')
    return refs


@_todo
def test_main_dry_run(tmp_path: Path,
                      capsys: pytest.CaptureFixture[str]) -> None:
    refs = _set(tmp_path)
    assert main(['--set-dir', str(tmp_path), '--dry-run']) == 0
    assert (refs / 's.md').read_text(encoding='utf-8') == 'a *b*\n*c* d\n'
    out = capsys.readouterr().out
    assert 's.md:1 joined' in out and 's.claude.md:1 joined' in out


@_todo
def test_main_applies_to_both_copies(tmp_path: Path) -> None:
    refs = _set(tmp_path)
    assert main(['--set-dir', str(tmp_path)]) == 0
    for name in ['s.md', 's.claude.md']:
        assert (refs / name).read_text(encoding='utf-8') == 'a *b\nc* d\n'


@_todo
def test_main_missing_refs_is_error(tmp_path: Path) -> None:
    assert main(['--set-dir', str(tmp_path)]) == 2


def test_main_rejects_unknown_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(['--set-dir', str(tmp_path), '--dryrun'])
