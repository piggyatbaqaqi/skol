"""Tests for bin/ocr_bakeoff_review.py (Trello E6-1a-2h2, 1Rc1a24L).

A scan set is built under ``tmp_path``: a manifest, baseline text,
page images (any bytes: the pages only link to them) and reference
transcriptions in the docs/ocr_handcheck.md conventions.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_manifest import Entry  # noqa: E402
from ocr_bakeoff_review import (  # noqa: E402
    STRUCTURE_ITEMS, build_parser, choose_spotcheck, compared_lines,
    diff_rows, freeze, grade_template, main, record_spotcheck,
    render_document, render_index, rubric_html, rubric_sections, spotcheck_counts,
    spotcheck_set, split_reference, tool_outputs)

HANDCHECK_MD = Path(__file__).resolve().parent.parent / 'docs' / \
    'ocr_handcheck.md'

REF = """<!-- page 7 -->
{{head}} SYDOWIA 1950
Inocybe borealis *sp. nov.*
Spores < 5 µm & smooth.

<!-- page 8 -->
Pileus 2–4 cm.
{{folio}} 8
"""


def entry(stem: str, group: str, set_dir: Optional[Path] = None,
          pages: tuple = (7, 8)) -> Entry:
    base = set_dir or Path('/nowhere')
    return Entry(stem=stem, pdf=base / 'pdfs' / f'{stem}.pdf',
                 text=base / 'baseline' / f'{stem}.txt', scan=True,
                 group=group, source_pages=pages)


def make_set(tmp_path: Path, refs: Optional[Dict[str, str]] = None,
             seed: int = 5) -> Path:
    """Four scans in two groups; ``refs`` maps stem -> reference."""
    docs = []
    for stem, group in (('s_a1', 'sydowia'), ('s_a2', 'sydowia'),
                        ('p_b1', 'persoonia'), ('p_b2', 'persoonia')):
        docs.append({'stem': stem, 'pdf': f'pdfs/{stem}.pdf',
                     'text': f'baseline/{stem}.txt', 'scan': True,
                     'group': group, 'source_pages': [7, 8]})
        for sub, name, data in (('pdfs', f'{stem}.pdf', '%PDF'),
                                ('baseline', f'{stem}.txt',
                                 'Inocybe borealis sp. nov.\n'
                                 'Spores < 6 um & smooth.\n'),
                                (f'pages/{stem}', 'page-007.png', 'png'),
                                (f'pages/{stem}', 'page-008.png', 'png')):
            (tmp_path / sub).mkdir(parents=True, exist_ok=True)
            (tmp_path / sub / name).write_text(data)
    (tmp_path / 'manifest.json').write_text(
        json.dumps({'version': 1, 'documents': docs}))
    (tmp_path / 'scans.json').write_text(json.dumps({'seed': seed}))
    (tmp_path / 'refs').mkdir()
    for stem, text in (refs or {}).items():
        (tmp_path / 'refs' / f'{stem}.md').write_text(text)
    return tmp_path


# --- references ----------------------------------------------------------

def test_split_reference() -> None:
    assert split_reference(REF) == {
        7: ['{{head}} SYDOWIA 1950', 'Inocybe borealis *sp. nov.*',
            'Spores < 5 µm & smooth.', ''],
        8: ['Pileus 2–4 cm.', '{{folio}} 8']}


def test_split_reference_text_before_the_first_page() -> None:
    with pytest.raises(ValueError):
        split_reference('stray line\n<!-- page 7 -->\nText\n')


def test_a_page_with_no_text_keeps_its_page() -> None:
    assert split_reference('<!-- page 3 -->\n<!-- page 4 -->\nX\n') == {
        3: [], 4: ['X']}


def test_compared_lines() -> None:
    assert compared_lines('<!-- page 7 -->\nA  \n\n   \nB\n') == ['A', 'B']


# --- spot-check counts ---------------------------------------------------

CLAUDE = '<!-- page 1 -->\nA\nB\n\nC\n<!-- page 2 -->\nD\nE\n'


def test_spotcheck_counts_each_kind() -> None:
    corrected = '<!-- page 1 -->\nA\nB fixed\n\nC\nF\n<!-- page 2 -->\nD\n'
    assert spotcheck_counts(CLAUDE, corrected) == {
        'lines': 5, 'changed': 1, 'added': 1, 'deleted': 1}


def test_spotcheck_counts_nothing_corrected() -> None:
    """Blank lines and trailing spaces are not corrections."""
    corrected = '<!-- page 1 -->\nA \nB\nC\n\n\n<!-- page 2 -->\nD\nE\n'
    assert spotcheck_counts(CLAUDE, corrected) == {
        'lines': 5, 'changed': 0, 'added': 0, 'deleted': 0}


def test_spotcheck_counts_uneven_replacement() -> None:
    """Two wrong lines rewritten as three: two changed, one added."""
    corrected = '<!-- page 1 -->\nA\nB1\nC1\nC2\n<!-- page 2 -->\nD\nE\n'
    assert spotcheck_counts(CLAUDE, corrected) == {
        'lines': 5, 'changed': 2, 'added': 1, 'deleted': 0}


def test_freeze(tmp_path: Path) -> None:
    (tmp_path / 's.md').write_text('first')
    assert freeze(tmp_path, 's') is True
    (tmp_path / 's.md').write_text('corrected')
    assert freeze(tmp_path, 's') is False
    assert (tmp_path / 's.claude.md').read_text() == 'first'


def test_freeze_without_a_reference(tmp_path: Path) -> None:
    assert freeze(tmp_path, 's') is False
    assert not (tmp_path / 's.claude.md').exists()


# --- which documents the operator checks ---------------------------------

def six_groups() -> List[Entry]:
    return [entry(f'{g}{n}', g) for g in ('jm', 'pe', 'cr', 'sy', 'my', 'bu')
            for n in range(5)]


def test_choose_spotcheck_one_per_group() -> None:
    chosen = choose_spotcheck(six_groups(), seed=1)
    assert list(chosen) == ['jm', 'pe', 'cr', 'sy', 'my', 'bu']
    assert all(stem.startswith(group) for group, stem in chosen.items())
    assert choose_spotcheck(six_groups(), seed=1) == chosen


def test_choose_spotcheck_depends_on_the_seed() -> None:
    draws = {tuple(choose_spotcheck(six_groups(), seed).values())
             for seed in range(20)}
    assert len(draws) > 1


def test_spotcheck_set_is_kept(tmp_path: Path) -> None:
    first = spotcheck_set(tmp_path, six_groups(), seed=1)
    record = json.loads((tmp_path / 'spotcheck.json').read_text())
    assert record['seed'] == 1 and record['chosen'] == first
    assert spotcheck_set(tmp_path, six_groups(), seed=2) == first


def test_record_spotcheck_keeps_the_structure_grades(tmp_path: Path) -> None:
    (tmp_path / 'refs').mkdir()
    (tmp_path / 'refs' / 's.claude.md').write_text(CLAUDE)
    (tmp_path / 'refs' / 's.md').write_text(CLAUDE.replace('B', 'B fixed'))
    (tmp_path / 'grades').mkdir()
    structure = {'grader': 'claude', 'tools': {}}
    (tmp_path / 'grades' / 's.json').write_text(
        json.dumps({'stem': 's', 'structure': structure}))
    spot = record_spotcheck(tmp_path, 's')
    assert spot == {'checker': 'operator', 'lines': 5, 'changed': 1,
                    'added': 0, 'deleted': 0}
    grades = json.loads((tmp_path / 'grades' / 's.json').read_text())
    assert grades == {'stem': 's', 'structure': structure, 'spotcheck': spot}


def test_record_spotcheck_starts_a_grade_file(tmp_path: Path) -> None:
    (tmp_path / 'refs').mkdir()
    (tmp_path / 'refs' / 's.claude.md').write_text(CLAUDE)
    (tmp_path / 'refs' / 's.md').write_text(CLAUDE)
    record_spotcheck(tmp_path, 's')
    grades = json.loads((tmp_path / 'grades' / 's.json').read_text())
    assert grades['stem'] == 's' and grades['spotcheck']['changed'] == 0


def test_record_spotcheck_needs_the_frozen_copy(tmp_path: Path) -> None:
    (tmp_path / 'refs').mkdir()
    (tmp_path / 'refs' / 's.md').write_text(CLAUDE)
    with pytest.raises(FileNotFoundError):
        record_spotcheck(tmp_path, 's')


# --- tool outputs and differences ----------------------------------------

def test_tool_outputs(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path / 'set')
    entries = [entry('s_a1', 'sydowia', set_dir),
               entry('p_b1', 'persoonia', set_dir)]
    batch1, batch2 = tmp_path / 'runs' / 'b1', tmp_path / 'runs' / 'b2'
    for batch, config, stems in ((batch1, 'docling', ['s_a1']),
                                 (batch2, 'docling', ['p_b1']),
                                 (batch2, 'granite', ['s_a1']),
                                 (batch2, 'olmocr', ['s_a1'])):
        out = batch / config
        out.mkdir(parents=True)
        if config != 'olmocr':   # unfinished: no run.json
            (out / 'run.json').write_text('{}')
        for stem in stems:
            (out / f'{stem}.md').write_text('x')
    found = tool_outputs(entries, [batch1, batch2])
    assert found == {
        'baseline': {'s_a1': set_dir / 'baseline' / 's_a1.txt',
                     'p_b1': set_dir / 'baseline' / 'p_b1.txt'},
        'docling': {'s_a1': batch1 / 'docling' / 's_a1.md',
                    'p_b1': batch2 / 'docling' / 'p_b1.md'},
        'granite': {'s_a1': batch2 / 'granite' / 's_a1.md'}}


def test_diff_rows_changed_and_added() -> None:
    assert diff_rows(['a', 'b', 'c'], ['a', 'x', 'c', 'd']) == [
        {'kind': 'same', 'line': 'a'},
        {'kind': 'changed', 'line': 'x', 'reference': 'b'},
        {'kind': 'same', 'line': 'c'},
        {'kind': 'added', 'line': 'd'}]


def test_diff_rows_missing() -> None:
    assert diff_rows(['a', 'b', 'c'], ['a', 'c']) == [
        {'kind': 'same', 'line': 'a'},
        {'kind': 'missing', 'line': 'b'},
        {'kind': 'same', 'line': 'c'}]


def test_diff_rows_uneven_replacement() -> None:
    assert diff_rows(['a', 'b'], ['x']) == [
        {'kind': 'changed', 'line': 'x', 'reference': 'a'},
        {'kind': 'missing', 'line': 'b'}]


# --- rubric and grade template -------------------------------------------

def test_rubric_sections_from_the_real_doc() -> None:
    rubric = rubric_sections(HANDCHECK_MD.read_text(encoding='utf-8'))
    assert rubric.startswith('## Spot-check rubric (operator)')
    assert '## Structure rubric' in rubric
    assert '| Item | 2 | 1 | 0 |' in rubric
    assert '## Automatic measures' not in rubric
    assert '## `grades/<stem>.json`' not in rubric


def test_rubric_sections_missing() -> None:
    with pytest.raises(ValueError):
        rubric_sections('## Structure rubric\n\ntext\n')


@pytest.mark.xfail(strict=True, reason='rubric_html not implemented yet')
def test_rubric_html_from_the_real_doc() -> None:
    """The operator reads the rubric formatted, not as Markdown."""
    html = rubric_html(rubric_sections(HANDCHECK_MD.read_text(
        encoding='utf-8')))
    assert '<h2>Spot-check rubric (operator)</h2>' in html
    assert '<h2>Structure rubric</h2>' in html
    assert '<table>' in html and '<th>Item</th>' in html
    assert '<strong>headings</strong>' in html
    assert '<li>' in html
    assert '| Item |' not in html and '## ' not in html


@pytest.mark.xfail(strict=True, reason='rubric_html not implemented yet')
def test_rubric_html_shows_raw_html_as_text() -> None:
    html = rubric_html('## Rubric\n\n<script>alert(1)</script>\n')
    assert '<script>' not in html
    assert '&lt;script&gt;' in html


def test_grade_template() -> None:
    template = grade_template('s', ['baseline', 'docling'], [7, 8])
    assert template['stem'] == 's'
    assert template['structure']['grader'] == 'claude'
    tools = template['structure']['tools']
    assert list(tools) == ['baseline', 'docling']
    assert list(tools['docling']) == ['7', '8']
    assert tools['docling']['8'] == {item: None for item in STRUCTURE_ITEMS}


# --- pages ---------------------------------------------------------------

def document_page(tmp_path: Path, spotcheck: bool = False,
                  ref: Optional[str] = REF) -> str:
    set_dir = make_set(tmp_path, {'s_a1': ref} if ref else {})
    one = entry('s_a1', 'sydowia', set_dir)
    outputs = tool_outputs([one], [])
    return render_document(one, set_dir, outputs, 'RUBRIC <TEXT>',
                           spotcheck)


def test_document_page_images_and_reference(tmp_path: Path) -> None:
    html = document_page(tmp_path)
    assert 'src="../pages/s_a1/page-007.png"' in html
    assert 'src="../pages/s_a1/page-008.png"' in html
    assert 'Spores &lt; 5 µm &amp; smooth.' in html
    assert 'Pileus 2–4 cm.' in html


def test_document_page_tools_and_differences(tmp_path: Path) -> None:
    html = document_page(tmp_path)
    assert 'baseline' in html and 'olmocr' not in html
    assert 'class="changed"' in html     # the baseline's "6 um"


def test_document_page_rubric_and_template(tmp_path: Path) -> None:
    html = document_page(tmp_path)
    assert 'RUBRIC &lt;TEXT&gt;' in html
    assert '&quot;reading_order&quot;: null' in html or \
        '"reading_order": null' in html


@pytest.mark.xfail(strict=True, reason='rubric_html not implemented yet')
def test_document_page_formats_the_rubric(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path, {'s_a1': REF})
    one = entry('s_a1', 'sydowia', set_dir)
    html = render_document(one, set_dir, tool_outputs([one], []),
                           '## Rubric\n\n| a | b |\n|---|---|\n| 1 | 2 |\n',
                           spotcheck=False)
    assert '<h2>Rubric</h2>' in html and '<td>1</td>' in html
    assert '| a | b |' not in html


def test_document_page_is_self_contained(tmp_path: Path) -> None:
    """Kept local: nothing fetched from the network."""
    html = document_page(tmp_path)
    assert 'http://' not in html and 'https://' not in html


def test_document_page_before_transcription(tmp_path: Path) -> None:
    html = document_page(tmp_path, ref=None)
    assert 'not transcribed yet' in html


def test_document_page_spotcheck_shows_corrections(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path, {'s_a1': REF})
    (set_dir / 'refs' / 's_a1.claude.md').write_text(REF)
    (set_dir / 'refs' / 's_a1.md').write_text(
        REF.replace('Pileus 2–4 cm.', 'Pileus 2–5 cm.'))
    one = entry('s_a1', 'sydowia', set_dir)
    html = render_document(one, set_dir, tool_outputs([one], []), '',
                           spotcheck=True)
    assert 'spot-check' in html
    assert 'Pileus 2–5 cm.' in html and 'Pileus 2–4 cm.' in html


def test_index(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path, {'s_a1': REF, 's_a2': REF})
    (set_dir / 'grades').mkdir()
    (set_dir / 'grades' / 's_a1.json').write_text(json.dumps(
        {'stem': 's_a1', 'spotcheck': {'checker': 'operator', 'lines': 4,
                                       'changed': 0, 'added': 0,
                                       'deleted': 0}}))
    entries = [entry(s, g, set_dir) for s, g in (
        ('s_a1', 'sydowia'), ('s_a2', 'sydowia'), ('p_b1', 'persoonia'))]
    html = render_index(entries, set_dir, {'sydowia': 's_a1'})
    for stem in ('s_a1', 's_a2', 'p_b1'):
        assert f'href="{stem}.html"' in html
    assert 'spot-check' in html
    assert 'checked' in html
    assert 'not transcribed' in html


# --- main ----------------------------------------------------------------

def test_main_writes_the_pages_and_freezes(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path, {'s_a1': REF})
    assert main(['--set-dir', str(set_dir)]) == 0
    review = set_dir / 'review'
    assert sorted(p.name for p in review.glob('*.html')) == [
        'index.html', 'p_b1.html', 'p_b2.html', 's_a1.html', 's_a2.html']
    assert (set_dir / 'refs' / 's_a1.claude.md').read_text() == REF
    chosen = json.loads((set_dir / 'spotcheck.json').read_text())
    assert chosen['seed'] == 5          # from scans.json
    assert set(chosen['chosen']) == {'sydowia', 'persoonia'}


def test_main_checked(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path, {'s_a1': REF})
    assert main(['--set-dir', str(set_dir)]) == 0
    (set_dir / 'refs' / 's_a1.md').write_text(REF + 'Added line\n')
    assert main(['--set-dir', str(set_dir), '--checked', 's_a1']) == 0
    grades: Dict[str, Any] = json.loads(
        (set_dir / 'grades' / 's_a1.json').read_text())
    assert grades['spotcheck']['added'] == 1


def test_main_checked_unknown_stem(tmp_path: Path) -> None:
    set_dir = make_set(tmp_path, {'s_a1': REF})
    assert main(['--set-dir', str(set_dir), '--checked', 'nope']) == 1


def test_main_checked_before_freezing(tmp_path: Path) -> None:
    """--checked on a reference never frozen is an error, not a freeze
    of the operator's corrected text."""
    set_dir = make_set(tmp_path, {'s_a1': REF})
    assert main(['--set-dir', str(set_dir), '--checked', 's_a1']) == 1
    assert not (set_dir / 'refs' / 's_a1.claude.md').exists()


def test_parser_is_strict(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--set-dir', str(tmp_path), '--nope'])


def test_parser_defaults(tmp_path: Path) -> None:
    args = build_parser().parse_args(['--set-dir', str(tmp_path)])
    assert (args.runs, args.checked, args.seed) == ([], None, None)
    assert args.rubric == HANDCHECK_MD
