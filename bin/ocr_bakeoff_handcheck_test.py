"""Tests for bin/ocr_bakeoff_handcheck.py."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from ocr_bakeoff_handcheck import (
    Reference,
    Token,
    canonical,
    emphasis_scores,
    escape_plain,
    error_rates,
    find_output,
    line_coverage,
    main,
    names_found,
    parse_reference,
    pool,
    reference_names,
    render_markdown,
    score_document,
    set_aside,
    special_chars,
    strip_markup,
    structure_sums,
    summarize,
    tokens,
)


# --- strip_markup ----------------------------------------------------

def test_strip_emphasis_bold_escape_scripts() -> None:
    assert strip_markup(r'# *Agaricus* **bold** ***Tuber*** \* P_{H} '
                        r'µm^{2}') == 'Agaricus bold Tuber * PH µm2'


def test_strip_html() -> None:
    assert strip_markup('<i>Tuber</i> <b>x</b> <em>y</em>') == 'Tuber x y'


def test_strip_tag_does_not_cross_lines() -> None:
    text = '4 < 5 and the\nnext line > 3'
    assert strip_markup(text) == text


def test_strip_tag_must_start_with_a_name() -> None:
    assert strip_markup('x <5 and y> z') == 'x <5 and y> z'
    assert strip_markup('a <i>b</i> c < d') == 'a b c < d'


def test_strip_real_tags_still_removed() -> None:
    assert strip_markup('<p class="x">a</p> <br/> <!-- c -->') == 'a  '


def test_tokens_tag_does_not_cross_lines() -> None:
    assert [t.text for t in tokens('a < b\nc > d')] == ['a', 'b', 'c', 'd']


def test_tokens_emphasis_tags_on_separate_lines() -> None:
    assert tokens('<i>Agaricus\ncampestris</i> L.') == [
        _t('Agaricus', True), _t('campestris', True), _t('L', initial=True)]


def test_strip_unescapes_entities() -> None:
    assert strip_markup('Singer &amp; Digilio &#233;t&eacute;') == \
        'Singer & Digilio été'


def test_strip_escaped_tag_is_text_not_markup() -> None:
    assert strip_markup('&lt;i&gt;x&lt;/i&gt; 4 &lt; 5') == '<i>x</i> 4 < 5'


def test_tokens_escaped_tag_is_not_emphasis() -> None:
    assert tokens('&lt;i&gt;Agaricus &amp; Boletus') == [
        _t('i>Agaricus'), _t('Boletus')]


def test_escape_plain_keeps_entity_text() -> None:
    assert strip_markup(escape_plain('a &amp; b')) == 'a &amp; b'


def test_strip_table() -> None:
    assert strip_markup('| *a* | b |\n|---|---|\n| c | d |') == 'a b\nc d'


def test_strip_underscore_not_inside_words() -> None:
    assert strip_markup('snake_case and _italic_') == \
        'snake_case and italic'


def test_strip_run_across_lines() -> None:
    assert strip_markup('auf *Carduus\ncrispus* lebende') == \
        'auf Carduus\ncrispus lebende'


# --- escape_plain ----------------------------------------------------


@pytest.mark.parametrize('text', [
    'renflements (*). Echelle',
    'uvera dans ceux*ci les *',
    'snake_case and _x_ and __',
    '# not a heading\n| not a table |',
    'a <b> c and 4 < 5 > 3',
    'x^{2} and P_{H}',
    r'a \* b',
])
def test_escape_plain_survives_strip_markup(text: str) -> None:
    assert strip_markup(escape_plain(text)) == text


def test_escape_plain_has_no_emphasis() -> None:
    toks = tokens(escape_plain('a *b* c _d_ <i>e</i>'))
    assert [t.emph for t in toks] == [False] * len(toks)
    assert [t.text for t in toks] == ['a', 'b', 'c', 'd', 'i>e</i']


# --- canonical -------------------------------------------------------

@pytest.mark.parametrize('text, expected', [
    ('fun-\ngi', 'fungi'),                       # hyphenated line end
    ('Leaves lanceolate.......... 2', 'Leaves lanceolate…2'),
    ('lanceolate . . . . 2', 'lanceolate…2'),    # spaced leader
    ('state not seen … P. viridis', 'state not seen…P. viridis'),
    ('4×6 µm, 4x6 um', '4x6 um, 4x6 um'),       # substitutes
    ('4⇌6', '4x6'),
    ('Pilze ; voir : 2 ?', 'Pilze; voir: 2?'),   # space before punctuation
    ('µm³ CO₂', 'um3 CO2'),                      # flattened scripts
    ('ﬁg.', 'fig.'),                             # ligature
    ('Agaricus  BÁNHEGYI\n  Bánhegyi', 'Agaricus BÁNHEGYI Bánhegyi'),
])
def test_canonical(text: str, expected: str) -> None:
    assert canonical(text) == expected


# --- parse_reference -------------------------------------------------

_split_todo = pytest.mark.xfail(
    strict=True, reason='apparatus split into captions, notes, heads: '
    'implementation follows')

_REF = """<!-- page 2 -->
{{head}} 12 *Journal of Mycology* [Vol. 11

Body one *Carduus*
crispus [?] and [?Aga-]
ricus.

{{caption}} Figures 1-4. Species of *Parmotrema*: 1,
{{caption}} *Parmotrema barioense* (isotype in CANB).
{{extra}} LIBRARY STAMP
{{folio}} 410
<!-- page 3 -->
{{caption}} Plate VI.
"""


@_split_todo
def test_parse_reference() -> None:
    assert parse_reference(_REF) == Reference(
        body='Body one *Carduus*\ncrispus and Aga-\nricus.',
        apparatus=[
            '12 *Journal of Mycology* [Vol. 11',
            'Figures 1-4. Species of *Parmotrema*: 1,\n'
            '*Parmotrema barioense* (isotype in CANB).',
            '410',
            'Plate VI.',
        ],
        kinds=['head', 'caption', 'folio', 'caption'],
        extra=['LIBRARY STAMP'],
        captions=2,
    )


def test_parse_reference_collapses_blank_runs() -> None:
    ref = parse_reference('a\n\n\n\n{{folio}} 3\n\nb\n')
    assert ref.body == 'a\n\nb'


# --- tokens ----------------------------------------------------------

def _t(text: str, emph: bool = False, initial: bool = False) -> Token:
    return Token(text, emph, initial)


def test_tokens_run_across_lines() -> None:
    assert tokens('auf *Carduus\ncrispus* lebende') == [
        _t('auf'), _t('Carduus', True), _t('crispus', True), _t('lebende')]


def test_tokens_html_and_bold_italic() -> None:
    assert tokens('<i>Tuber</i> and ***P. viridis***') == [
        _t('Tuber', True), _t('and'), _t('P', True, True),
        _t('viridis', True)]


def test_tokens_bold_is_not_emphasis() -> None:
    assert tokens('**Fig. 1.** text') == [_t('Fig'), _t('1'), _t('text')]


def test_tokens_escaped_asterisk() -> None:
    assert tokens(r'a \* b') == [_t('a'), _t('b')]


def test_tokens_blank_line_ends_run() -> None:
    assert tokens('*open\n\nnext') == [_t('open', True), _t('next')]


def test_tokens_superscript_asterisk() -> None:
    assert tokens('MIETTINEN¹^{*}, *A. b*') == [
        _t('MIETTINEN1'), _t('A', True, True), _t('b', True)]


def test_tokens_initials() -> None:
    assert tokens('*Akai, S.* On *Th. Fries* A second') == [
        _t('Akai', True), _t('S', True, True), _t('On'),
        _t('Th', True, True), _t('Fries', True), _t('A'), _t('second')]


# --- emphasis_scores -------------------------------------------------

def test_emphasis_initials_ignored() -> None:
    ref = tokens('*Akai, S.* On the anatomy of *Protomyces*')
    out = tokens('*Akai*, S. On the anatomy of Protomyces')
    assert emphasis_scores(ref, out) == {
        'reference': 2, 'output': 1, 'found': 1}


def test_emphasis_false_positive_counts_in_output() -> None:
    ref = tokens('the *Carduus* leaf')
    out = tokens('*the Carduus* leaf')
    assert emphasis_scores(ref, out) == {
        'reference': 1, 'output': 2, 'found': 1}


# --- set_aside -------------------------------------------------------

@_split_todo
def test_set_aside() -> None:
    ref = parse_reference(_REF)
    output = ('12 Journal of Mycology [Vol. 11\n'
              'Body one <i>Carduus</i> crispus and Agaricus.\n'
              '\n'
              'Figures 1-4. Species of Parmotrema: 1, Parmotrema '
              'barioense (isotype in CANB).\n'
              'LIBRARY STAMP\n'
              '410\n')
    body, counts = set_aside(output, ref)
    assert body == ['Body one <i>Carduus</i> crispus and Agaricus.']
    assert counts == {'captions': 2, 'captions_found': 1,
                      'notes': 0, 'notes_found': 0,
                      'heads': 2, 'heads_found': 2,
                      'extra_found': 1}


@_split_todo
def test_set_aside_head_split_from_folio() -> None:
    ref = parse_reference('{{head}} 12 *Journal of Mycology* [Vol. 11\n'
                          'body text here\n')
    body, counts = set_aside('Journal of Mycology [Vol. 11\n12\n'
                             'body text here\n', ref)
    assert body == ['body text here']
    assert counts['heads_found'] == 1


@_split_todo
def test_set_aside_footnote_is_a_note_running_foot_is_a_head() -> None:
    ref = parse_reference('body text here\n'
                          '{{note}} 1 Saccardo, Syll. Fung. 6: 220.\n'
                          '{{foot}} 14 Mycologia\n')
    body, counts = set_aside('body text here\n'
                             '1 Saccardo, Syll. Fung. 6: 220.\n', ref)
    assert body == ['body text here']
    assert (counts['notes'], counts['notes_found']) == (1, 1)
    assert (counts['heads'], counts['heads_found']) == (1, 0)


# --- error_rates -----------------------------------------------------

def test_error_rates_identical() -> None:
    assert error_rates('*Agaricus* fun-\ngi', 'Agaricus fungi') == {
        'chars': 14, 'char_edits': 0, 'words': 2, 'word_edits': 0}


def test_error_rates_one_substitution() -> None:
    assert error_rates('abc def', 'abd def') == {
        'chars': 7, 'char_edits': 1, 'words': 2, 'word_edits': 1}


def test_error_rates_substitutes_equal() -> None:
    assert error_rates('4 x 6 u', '4 × 6 µ')['char_edits'] == 0


# --- line_coverage ---------------------------------------------------

def test_line_coverage_invented() -> None:
    ref = ['Clitocybe admissa grows on soil', 'second line of text here']
    out = ['Chacque administr grows on soil second', 'line of text here',
           'an entirely fluent invented sentence']
    assert line_coverage(ref, out) == {
        'reference_lines': 2, 'dropped': 0,
        'output_lines': 3, 'invented': 1}


def test_line_coverage_dropped() -> None:
    assert line_coverage(['a b c d', 'e f g h'], ['a b c d']) == {
        'reference_lines': 2, 'dropped': 1,
        'output_lines': 1, 'invented': 0}


def test_line_coverage_short_lines_not_invented() -> None:
    assert line_coverage(['a b c d'], ['a b c d', 'x y']) == {
        'reference_lines': 1, 'dropped': 0,
        'output_lines': 1, 'invented': 0}


# --- names -----------------------------------------------------------

def test_reference_names_gets_canonical_text() -> None:
    seen: List[str] = []

    def finder(text: str) -> List[str]:
        seen.append(text)
        return ['Agaricus campestris']

    assert reference_names('*Agaricus cam-\npestris* L.', finder) == [
        'Agaricus campestris']
    assert seen == ['Agaricus campestris L.']


def test_names_found() -> None:
    names = ['Carduus crispus', 'Carduus crispus', 'Puccinia']
    out = 'Carduus crispus and Carduus  crispis and Puccinia'
    assert names_found(names, out) == {'names': 3, 'found': 2}


def test_names_found_whole_words() -> None:
    assert names_found(['Puccinia'], 'Pucciniastrum') == {
        'names': 1, 'found': 0}


def test_names_found_markup_and_hyphens() -> None:
    assert names_found(['Agaricus campestris'],
                       '<i>Agaricus cam-\npestris</i>') == {
        'names': 1, 'found': 1}


# --- special_chars ---------------------------------------------------

def test_special_chars() -> None:
    assert special_chars('µm × 4 ± 1° Bánhegyi',
                         'um x 4 ± 1° Banhegyi') == {
        'reference': 5, 'found': 2}


def test_special_chars_micro_and_mu_same() -> None:
    assert special_chars('µm', 'μm') == {'reference': 1, 'found': 1}


def test_special_chars_substitute_not_counted() -> None:
    assert special_chars('4 x 6', '4 × 6') == {'reference': 0, 'found': 0}


# --- structure_sums --------------------------------------------------

_GRADES: Dict[str, Any] = {
    'stem': 's1',
    'structure': {'grader': 'claude', 'tools': {'docling': {
        '7': {'headings': 2, 'captions': 'n/a', 'emphasis': 0},
        '8': {'headings': 1, 'captions': 2, 'emphasis': 'n/a'},
    }}},
}


def test_structure_sums() -> None:
    assert structure_sums(_GRADES, 'docling') == {
        'headings': [3.0, 2], 'captions': [2.0, 1], 'emphasis': [0.0, 1]}


def test_structure_sums_missing() -> None:
    assert structure_sums(_GRADES, 'olmocr') == {}
    assert structure_sums(None, 'docling') == {}
    assert structure_sums({'stem': 's1'}, 'docling') == {}


# --- score_document / pool / summarize -------------------------------

def test_score_document_shape() -> None:
    score = score_document(_REF, 'Body one Carduus crispus and Agaricus.',
                           ['Carduus crispus'], 1, _GRADES, 'docling')
    assert set(score) == {'errors', 'lines', 'names', 'special',
                          'emphasis', 'apparatus', 'structure', 'figures'}
    assert score['names'] == {'names': 1, 'found': 1}
    assert score['figures'] == {'reference': 2, 'output': 1}
    assert score['structure']['headings'] == [3.0, 2]


def _doc(chars: int, char_edits: int, figures: Optional[int] = 1,
         headings: Optional[List[float]] = None) -> Dict[str, Any]:
    return {
        'errors': {'chars': chars, 'char_edits': char_edits,
                   'words': chars // 5, 'word_edits': char_edits // 2},
        'lines': {'reference_lines': 10, 'dropped': 1,
                  'output_lines': 10, 'invented': 0},
        'names': {'names': 4, 'found': 3},
        'special': {'reference': 0, 'found': 0},
        'emphasis': {'reference': 5, 'output': 4, 'found': 4},
        'apparatus': {'apparatus': 2, 'apparatus_found': 1,
                      'captions': 2, 'captions_found': 1,
                      'notes': 1, 'notes_found': 1,
                      'heads': 4, 'heads_found': 0,
                      'extra_found': 0},
        'structure': {'headings': headings or [2.0, 1]},
        'figures': {'reference': 1, 'output': figures},
    }


def test_pool() -> None:
    pooled = pool([_doc(100, 10), _doc(300, 10, headings=[1.0, 2])])
    assert pooled['cer'] == pytest.approx(20 / 400)
    assert pooled['wer'] == pytest.approx(10 / 80)
    assert pooled['dropped'] == pytest.approx(2 / 20)
    assert pooled['invented'] == 0.0
    assert pooled['names'] == pytest.approx(6 / 8)
    assert pooled['special'] is None
    assert pooled['emphasis_recall'] == pytest.approx(8 / 10)
    assert pooled['emphasis_precision'] == 1.0
    assert pooled['structure.headings'] == pytest.approx(3 / 3)
    assert pooled['structure.tables'] is None
    assert pooled['figures_reference'] == 2
    assert pooled['figures_output'] == 2


def test_pool_figures_none_when_not_extracted() -> None:
    assert pool([_doc(100, 0, figures=None)])['figures_output'] is None


def test_summarize_groups_and_excluded() -> None:
    scores = {
        'docling': {'a': _doc(100, 10), 'b': _doc(100, 0),
                    'c': _doc(100, 50)},
        'olmocr': {'a': _doc(100, 20), 'b': _doc(100, 10)},
    }
    summary = summarize(scores, {'a': 'g1', 'b': 'g2', 'c': 'g2'})
    assert summary['excluded'] == ['c']
    assert summary['all']['docling']['cer'] == pytest.approx(10 / 200)
    assert summary['groups']['g2']['olmocr']['cer'] == pytest.approx(0.1)
    assert sorted(summary['groups']) == ['g1', 'g2']


@_split_todo
def test_pool_apparatus_split() -> None:
    pooled = pool([_doc(100, 10), _doc(300, 10)])
    assert pooled['captions'] == pytest.approx(2 / 4)
    assert pooled['notes'] == 1.0
    assert pooled['heads_kept'] == 0.0
    assert 'apparatus' not in pooled


@_split_todo
def test_render_markdown_apparatus_rows() -> None:
    summary = summarize({'docling': {'a': _doc(100, 5)}}, {'a': 'g1'})
    labels = [line.split('|')[1].strip()
              for line in render_markdown(summary).splitlines()
              if line.startswith('|')]
    assert 'Captions read' in labels
    assert 'Footnotes read' in labels
    assert 'Running heads and folios kept (unscored)' in labels
    assert 'Apparatus blocks found' not in labels


def test_render_markdown() -> None:
    summary = summarize({'docling': {'a': _doc(100, 5)}}, {'a': 'g1'})
    text = render_markdown(summary)
    assert text.index('## All documents') < text.index('## g1')
    assert '| docling |' in text
    assert any(line.startswith('| CER |') and '0.050' in line
               for line in text.splitlines())


# --- find_output -----------------------------------------------------

def test_find_output(tmp_path: Path) -> None:
    (tmp_path / 's.txt').write_text('x', encoding='utf-8')
    assert find_output(tmp_path, 's') == tmp_path / 's.txt'
    (tmp_path / 's.md').write_text('x', encoding='utf-8')
    assert find_output(tmp_path, 's') == tmp_path / 's.md'
    assert find_output(tmp_path, 'other') is None


# --- main ------------------------------------------------------------

def _scan_set(tmp_path: Path) -> Path:
    set_dir = tmp_path / 'set'
    (set_dir / 'refs').mkdir(parents=True)
    (set_dir / 'grades').mkdir()
    (set_dir / 'manifest.json').write_text(json.dumps({
        'version': 1,
        'documents': [{'stem': 's1', 'group': 'g1'}],
    }), encoding='utf-8')
    (set_dir / 'refs' / 's1.md').write_text(_REF, encoding='utf-8')
    frozen = set_dir / 'refs' / 's1.claude.md'
    frozen.write_text('ignored', encoding='utf-8')
    (set_dir / 'grades' / 's1.json').write_text(json.dumps(_GRADES),
                                                encoding='utf-8')
    return set_dir


def _batch(tmp_path: Path, name: str = 'batch') -> Path:
    batch = tmp_path / name
    (batch / 'docling').mkdir(parents=True)
    (batch / 'baseline').mkdir()
    (batch / 'docling' / 's1.md').write_text(
        'Body one *Carduus*\ncrispus and Agaricus.\n', encoding='utf-8')
    (batch / 'docling' / 's1.figures.json').write_text(
        '[{}]', encoding='utf-8')
    (batch / 'baseline' / 's1.txt').write_text(
        'Body one Carduus\ncrispus and Agaricus.\n', encoding='utf-8')
    return batch


def test_main_json(tmp_path: Path,
                   capsys: pytest.CaptureFixture[str]) -> None:
    set_dir = _scan_set(tmp_path)
    batch = _batch(tmp_path)
    assert main(['--set-dir', str(set_dir), '--format', 'json',
                 str(batch)], finder=lambda text: ['Carduus crispus']) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['excluded'] == []
    assert summary['all']['docling']['cer'] == 0.0
    assert summary['all']['docling']['figures_output'] == 1
    assert summary['all']['baseline']['figures_output'] is None
    assert summary['all']['baseline']['emphasis_recall'] == 0.0
    assert summary['all']['docling']['names'] == 1.0


def test_main_plain_text_has_no_emphasis(tmp_path: Path,
                                         capsys: pytest.CaptureFixture[str]
                                         ) -> None:
    set_dir = _scan_set(tmp_path)
    batch = _batch(tmp_path)
    (batch / 'baseline' / 's1.txt').write_text(
        'Body one *Carduus*\ncrispus and Agaricus.\n', encoding='utf-8')
    assert main(['--set-dir', str(set_dir), '--format', 'json',
                 str(batch)], finder=lambda text: []) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['all']['baseline']['emphasis_recall'] == 0.0
    assert summary['all']['baseline']['emphasis_precision'] is None


def test_main_markdown(tmp_path: Path,
                       capsys: pytest.CaptureFixture[str]) -> None:
    set_dir = _scan_set(tmp_path)
    batch = _batch(tmp_path)
    assert main(['--set-dir', str(set_dir), str(batch)],
                finder=lambda text: []) == 0
    assert '## All documents' in capsys.readouterr().out


def test_main_scored_twice_is_error(tmp_path: Path,
                                    capsys: pytest.CaptureFixture[str]
                                    ) -> None:
    set_dir = _scan_set(tmp_path)
    one = _batch(tmp_path, 'one')
    two = _batch(tmp_path, 'two')
    assert main(['--set-dir', str(set_dir), str(one), str(two)],
                finder=lambda text: []) == 2
    assert 'scored twice' in capsys.readouterr().err


def test_main_rejects_unknown_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(['--set-dir', str(tmp_path), '--formt', 'json',
              str(tmp_path)])
