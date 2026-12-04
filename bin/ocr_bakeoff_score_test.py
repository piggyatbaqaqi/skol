"""Tests for bin/ocr_bakeoff_score.py."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_score import (  # noqa: E402
    Block, Heading, Parsed, Truth, build_parser, caption_scores,
    heading_scores, italic_scores, load_taxpub_truth, main, normalize,
    parse_markdown, parse_plain_text, reading_order, score, table_scores,
    word_scores)

P1 = ('Hygrocybe is a genus of brightly coloured waxcap mushrooms that '
      'fruit in grassland.')
P2 = ('Specimens were dried and deposited in the herbarium of the '
      'Guangdong Institute of Microbiology.')
P3 = ('Differs from Hygrocybe by the grey pileus and the strongly '
      'decurrent lamellae.')
CAPTION = ('Basidiomata of Sinohygrocybe tomentosipes in the field near '
           'Guangzhou.')

# A cut-down TaxPub article with each structure the scorer reads.
XML = f'''<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:tp="http://www.plazi.org/taxpub">
 <front><article-meta><title-group><article-title>A new genus
 </article-title></title-group></article-meta></front>
 <body>
  <sec><title>Introduction</title>
   <p>{P1.replace('Hygrocybe', '<italic><tp:taxon-name><tp:taxon-name-part>'
                  'Hygrocybe</tp:taxon-name-part></tp:taxon-name></italic>',
                  1)}</p>
   <fig><label>Figure 1.</label><caption><p>{CAPTION}</p></caption></fig>
  </sec>
  <sec><title>Materials and methods</title>
   <p>{P2.replace('herbarium', '<italic>herbarium</italic>')}</p>
   <table-wrap><label>Table 1.</label><table>
    <tr><th>Species</th><th>Voucher</th></tr>
    <tr><td>S. tomentosipes</td><td>GDGM 50061</td></tr>
    <tr><td></td><td>GDGM 50061</td></tr>
   </table></table-wrap>
  </sec>
  <sec><title>Taxonomy</title>
   <tp:taxon-treatment>
    <tp:treatment-sec sec-type="diagnosis"><title>Diagnosis.</title>
     <p>{P3}</p>
    </tp:treatment-sec>
   </tp:taxon-treatment>
  </sec>
 </body>
 <back><ref-list><ref><mixed-citation>Ref text</mixed-citation></ref>
 </ref-list></back>
</article>'''.encode()


@pytest.fixture
def truth() -> Truth:
    return load_taxpub_truth(XML)


def parsed(*blocks: Block, italics: tuple = (),
           tables: tuple = ()) -> Parsed:
    return Parsed(list(blocks), list(italics), [list(t) for t in tables])


class TestNormalize:
    @pytest.mark.parametrize('raw,expected', [
        ('Diagnosis.', 'diagnosis'),
        ('  Materials   and\nmethods: ', 'materials and methods'),
        ('2. Materials and methods', 'materials and methods'),
        ('IV. Discussion', 'discussion'),
        ('fun-\ngi', 'fungi'),
        ('ﬁeld', 'field'),          # fi ligature
        ('Hygrocybe conica', 'hygrocybe conica'),
        ('fun\u00adgi', 'fungi'),     # soft hyphen
        # Invisible format characters (Unicode category Cf).  Pensoft's
        # TaxPub XML starts every <title> with U+FEFF; none of the OCR
        # tools reproduce it (smoke run 2026-12-03).
        pytest.param('\ufeffIntroduction', 'introduction',
                     marks=pytest.mark.xfail(strict=True,
                                             reason='Cf not stripped yet')),
        pytest.param('Hygro\u200bcybe', 'hygrocybe',     # zero-width space
                     marks=pytest.mark.xfail(strict=True,
                                             reason='Cf not stripped yet')),
        pytest.param('Materials\u2060 and methods', 'materials and methods',
                     marks=pytest.mark.xfail(strict=True,
                                             reason='Cf not stripped yet')),
    ])
    def test_forms(self, raw: str, expected: str) -> None:
        assert normalize(raw) == expected


class TestLoadTaxpubTruth:
    def test_headings_with_kinds(self, truth: Truth) -> None:
        assert truth.headings == [
            Heading('Introduction', 'sec'),
            Heading('Materials and methods', 'sec'),
            Heading('Taxonomy', 'sec'),
            Heading('Diagnosis.', 'treatment-sec'),
        ]

    def test_italics(self, truth: Truth) -> None:
        assert truth.italics == ['Hygrocybe', 'herbarium']
        assert truth.taxon_italics == ['Hygrocybe']

    def test_body_paragraphs_exclude_captions(self, truth: Truth) -> None:
        assert truth.paragraphs == [P1, P2, P3]

    def test_tables_keep_non_empty_cells(self, truth: Truth) -> None:
        assert truth.tables == [['Species', 'Voucher', 'S. tomentosipes',
                                 'GDGM 50061', 'GDGM 50061']]

    def test_captions(self, truth: Truth) -> None:
        assert truth.captions == [CAPTION]

    def test_body_text_excludes_front_and_back(self, truth: Truth) -> None:
        assert 'waxcap' in truth.body_text
        assert 'GDGM 50061' in truth.body_text
        assert 'A new genus' not in truth.body_text
        assert 'Ref text' not in truth.body_text


class TestParseMarkdown:
    def test_headings_and_paragraphs(self) -> None:
        result = parse_markdown(
            '# A new genus\n\n## Introduction\n\nFirst line\n'
            'continues here.\n\n<!-- image -->\n\nSecond.\n')
        assert result.blocks == [
            Block('heading', 'A new genus'),
            Block('heading', 'Introduction'),
            Block('paragraph', 'First line\ncontinues here.'),
            Block('paragraph', 'Second.'),
        ]

    def test_italic_forms(self) -> None:
        result = parse_markdown(
            'An *Hygrocybe* and _Russula_ and <i>Amanita muscaria</i> '
            'and <em>Boletus</em>, but **bold** is not italic.')
        assert result.italics == ['Hygrocybe', 'Russula',
                                  'Amanita muscaria', 'Boletus']
        assert result.blocks[0].text == (
            'An Hygrocybe and Russula and Amanita muscaria and Boletus, '
            'but bold is not italic.')

    def test_snake_case_is_not_italic(self) -> None:
        assert parse_markdown('see file_name_here').italics == []

    def test_pipe_table(self) -> None:
        result = parse_markdown(
            'Before.\n\n| Species | Voucher |\n|---|---|\n'
            '| S. tomentosipes | GDGM 50061 |\n\nAfter.\n')
        assert result.tables == [['Species', 'Voucher', 'S. tomentosipes',
                                  'GDGM 50061']]
        assert [b.kind for b in result.blocks] == ['paragraph', 'table',
                                                   'paragraph']

    def test_html_table_over_several_lines(self) -> None:
        result = parse_markdown(
            '<table>\n<tr><th>Species</th><th>Voucher</th></tr>\n'
            '<tr><td><i>S. tomentosipes</i></td><td>GDGM 50061</td></tr>\n'
            '</table>\n')
        assert result.tables == [['Species', 'Voucher', 'S. tomentosipes',
                                  'GDGM 50061']]
        assert [b.kind for b in result.blocks] == ['table']
        assert result.italics == ['S. tomentosipes']

    def test_text_property_joins_blocks(self) -> None:
        assert parse_markdown('# A\n\nB\n').text == 'A\n\nB'


class TestParsePlainText:
    def test_paragraphs_only(self) -> None:
        result = parse_plain_text('Introduction\nFirst.\n\n\nSecond.\n')
        assert result.blocks == [Block('paragraph', 'Introduction\nFirst.'),
                                 Block('paragraph', 'Second.')]
        assert result.italics == []
        assert result.tables == []


class TestHeadingScores:
    def test_as_heading_and_run_in(self, truth: Truth) -> None:
        out = parsed(Block('heading', '1. Introduction'),
                     Block('paragraph', 'Materials and methods\nSpecimens'),
                     Block('paragraph', 'Diagnosis. Differs from ...'))
        assert heading_scores(truth, out) == {
            'sec': {'total': 3, 'as_heading': 1, 'at_block_start': 2,
                    'at_line_start': 2},
            'treatment-sec': {'total': 1, 'as_heading': 0,
                              'at_block_start': 1, 'at_line_start': 1},
        }

    def test_line_start_inside_a_block(self, truth: Truth) -> None:
        # Operator, 2026-11-30: article.txt has a blank line only between
        # pages, so its titles start lines, not blocks.
        out = parse_plain_text(
            'A new genus\nIntroduction\nHygrocybe is a genus ...\n'
            'Diagnosis. Differs from ...\n')
        scores = heading_scores(truth, out)
        assert scores['sec']['at_block_start'] == 0
        assert scores['sec']['at_line_start'] == 1
        assert scores['treatment-sec']['at_line_start'] == 1

    @pytest.mark.xfail(strict=True, reason='Cf not stripped yet')
    def test_title_with_a_byte_order_mark(self) -> None:
        # MycoKeys 2022-2025 XML: '<title>\ufeffIntroduction</title>'.
        xml = ('<article><body><sec><title>\ufeffIntroduction</title>'
               '<p>Text.</p></sec></body></article>').encode()
        out = parsed(Block('heading', 'Introduction'))
        assert heading_scores(load_taxpub_truth(xml), out)['sec'] == {
            'total': 1, 'as_heading': 1, 'at_block_start': 1,
            'at_line_start': 1}

    def test_title_inside_a_block_does_not_count(self,
                                                 truth: Truth) -> None:
        out = parsed(Block('paragraph', 'See the Introduction above.'))
        assert heading_scores(truth, out)['sec']['at_block_start'] == 0
        assert heading_scores(truth, out)['sec']['at_line_start'] == 0


class TestItalicScores:
    def test_found_is_case_and_space_insensitive(self,
                                                 truth: Truth) -> None:
        out = parsed(italics=('hygrocybe ', 'Russula'))
        assert italic_scores(truth, out) == {
            'all': {'total': 2, 'found': 1},
            'taxon': {'total': 1, 'found': 1},
        }

    def test_roman_text_is_not_italic(self, truth: Truth) -> None:
        out = parsed(Block('paragraph', P1))
        assert italic_scores(truth, out)['taxon']['found'] == 0


class TestReadingOrder:
    def test_in_order(self, truth: Truth) -> None:
        out = parsed(Block('paragraph', P1), Block('paragraph', P2),
                     Block('paragraph', P3))
        assert reading_order(truth, out) == {
            'total': 3, 'found': 3, 'pairwise_order': 1.0}

    def test_swapped_and_missing(self, truth: Truth) -> None:
        out = parsed(Block('paragraph', P3), Block('paragraph', P1))
        result = reading_order(truth, out)
        assert result['found'] == 2
        assert result['pairwise_order'] == 0.0

    def test_found_across_a_hyphenated_line_break(self,
                                                  truth: Truth) -> None:
        broken = P1.replace('brightly', 'bright-\nly')
        out = parsed(Block('paragraph', broken))
        assert reading_order(truth, out)['found'] == 1

    def test_fewer_than_two_found_is_in_order(self, truth: Truth) -> None:
        assert reading_order(truth, parsed())['pairwise_order'] == 1.0


class TestTableScores:
    def test_cells_are_distinct_per_table(self, truth: Truth) -> None:
        out = parsed(tables=(['species', 'GDGM 50061'],
                             ['Unrelated']))
        assert table_scores(truth, out) == {
            'truth_tables': 1, 'output_tables': 2,
            'cells_total': 4, 'cells_found': 2}

    def test_cells_in_paragraphs_do_not_count(self, truth: Truth) -> None:
        out = parsed(Block('paragraph', 'Species Voucher GDGM 50061'))
        assert table_scores(truth, out)['cells_found'] == 0


class TestCaptionScores:
    def test_separate(self, truth: Truth) -> None:
        out = parsed(Block('paragraph', P1),
                     Block('paragraph', 'Figure 1. ' + CAPTION))
        assert caption_scores(truth, out) == {
            'total': 1, 'separate': 1, 'merged': 0, 'missing': 0}

    def test_merged_into_body_paragraph(self, truth: Truth) -> None:
        out = parsed(Block('paragraph', P1 + ' ' + CAPTION))
        assert caption_scores(truth, out)['merged'] == 1

    def test_missing(self, truth: Truth) -> None:
        assert caption_scores(truth, parsed())['missing'] == 1


class TestWordScores:
    def test_identical_text(self) -> None:
        t = Truth(body_text='a b b c')
        assert word_scores(t, parsed(Block('paragraph', 'A b, b c.'))) == {
            'precision': 1.0, 'recall': 1.0}

    def test_counts_are_a_multiset(self) -> None:
        t = Truth(body_text='a b b c')
        result = word_scores(t, parsed(Block('paragraph', 'a b x')))
        assert result['precision'] == pytest.approx(2 / 3)
        assert result['recall'] == pytest.approx(2 / 4)

    def test_empty_output(self) -> None:
        t = Truth(body_text='a')
        assert word_scores(t, parsed()) == {'precision': 0.0,
                                            'recall': 0.0}


class TestScore:
    def test_has_every_measure(self, truth: Truth) -> None:
        result = score(truth, parse_markdown('## Introduction\n\n' + P1))
        assert set(result) == {'headings', 'italics', 'reading_order',
                               'tables', 'captions', 'words'}
        json.dumps(result)


class TestCli:
    def test_parser_is_strict(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(['--truth', 'a', '--output', 'b',
                                       '--no-such-flag'])

    def test_format_defaults_to_markdown(self) -> None:
        args = build_parser().parse_args(['--truth', 'a', '--output', 'b'])
        assert args.format == 'markdown'

    def test_main_prints_json(self, tmp_path: Path,
                              capsys: pytest.CaptureFixture[str]) -> None:
        (tmp_path / 'a.xml').write_bytes(XML)
        (tmp_path / 'a.txt').write_text(P1 + '\n\n' + P2)
        assert main(['--truth', str(tmp_path / 'a.xml'),
                     '--output', str(tmp_path / 'a.txt'),
                     '--format', 'text']) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['reading_order']['found'] == 2
