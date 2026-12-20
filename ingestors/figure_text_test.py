"""Tests for ingestors/figure_text.py (Figure-text, 2026-12-20)."""
from __future__ import annotations

import pytest

from ingestors.figure_text import (
    CAPTION_TAG,
    FIGURE_TEXT_TAG,
    FigureTextSpan,
    mark_figure_text,
    split_caption,
)

PENDING = pytest.mark.xfail(strict=True, raises=NotImplementedError,
                            reason='Figure-text pass not implemented yet')


def test_tags() -> None:
    assert (FIGURE_TEXT_TAG, CAPTION_TAG) == ('Figure-text',
                                              'Figure-caption')


# ---------------------------------------------------------------------
# split_caption: what is figure text and what is caption
# ---------------------------------------------------------------------

# Hand spans from the 190 files (2026-12-20), noise above a caption.
@PENDING
@pytest.mark.parametrize('text, expected', [
    ('QO\n\nFig. 3. Boidinia luteola (holotype). a) Fruit body section',
     ('QO', 'Fig. 3. Boidinia luteola (holotype). a) Fruit body section')),
    ('00006\nu)\nQUQO\n\nFigs. 19-21. — 19. Galerina lyophylloides',
     ('00006\nu)\nQUQO', 'Figs. 19-21. — 19. Galerina lyophylloides')),
    ('25°\n\n120° n0°\n\nFig. 2. Miriquidica mexicana, distribution.',
     ('25°\n\n120° n0°', 'Fig. 2. Miriquidica mexicana, distribution.')),
    # No blank line between them.
    ('SE\nFig. 4. Conocybe incarnata. A. Basidiocarps (x 1)',
     ('SE', 'Fig. 4. Conocybe incarnata. A. Basidiocarps (x 1)')),
    # A capitalised opener in any case, and any figure word.
    ('12 14 16 18 20\nFIG. 1. Effect of biotin on growth',
     ('12 14 16 18 20', 'FIG. 1. Effect of biotin on growth')),
    ('AUDI ME Ne\n\nPlate 1. Basidiospores under SEM.',
     ('AUDI ME Ne', 'Plate 1. Basidiospores under SEM.')),
    # The caption need not read as caption text by itself; it is
    # already labelled one.  Only its first line has to open with a
    # figure word.
    ('nl\n\nFigs. 41 —48 (legend on p. 413).',
     ('nl', 'Figs. 41 —48 (legend on p. 413).')),
    # Only the first caption line counts; later ones stay put.
    ('b\nb\nFig. 15. Leccinum variicolor.\nFig. 16. L. scabrum.',
     ('b\nb', 'Fig. 15. Leccinum variicolor.\nFig. 16. L. scabrum.')),
])
def test_figure_text_above_a_caption(text: str, expected: tuple) -> None:
    assert split_caption(text) == expected


# Wrapped caption and citation text stays in the caption.
@PENDING
@pytest.mark.parametrize('text', [
    # A caption that already opens with its figure word.
    'Fig. 3. Spores.\nFig. 4. Basidia.',
    'Figs. 1-3. Synchytrium sambuci.',
    # A lower-case figure word: prose that wrapped.
    'The character of the asci is shown in\nfigure 13, Diaporthe oncostoma',
    'Pilze Schweiz 4 (1995) pl. 255 (as M. puellaris);\npl. 9b (as L. rhacodes)',
    # A figure reference above: a caption list that wrapped.
    'and no pores. Fig. 29. Fracchiaea heterogena.\nFIG. 30. Coronophora.',
    'cells. Fro. 1. Ceratiomyxa. FIG. 2. Tubifera,\nFIG. 3. Cribraria.',
    'Selected icons. Bres., Iconogr. mycol. 3 (1928) pl. 108;\n'
    'Pl. 266; Marchand, Champ. Nord Midi 9 (1986) pl. 840',
    # No figure word at the start of any line.
    'Map of Transkei',
    'in vitro in vivo',
    # Nothing but blank lines above.
    '\n\nFig. 2. Spores.',
    # Empty.
    '',
])
def test_no_figure_text(text: str) -> None:
    assert split_caption(text) is None


@PENDING
def test_figure_word_must_start_the_line() -> None:
    """A figure word inside a line is a reference, not where the
    caption opens."""
    assert split_caption('Ch.\nSee Fig. 4. Coprinus') is None


@PENDING
def test_leading_space_before_the_figure_word() -> None:
    assert split_caption('a b c\n  Fig. 2. Stages of teliospore') == (
        'a b c', '  Fig. 2. Stages of teliospore')


# ---------------------------------------------------------------------
# mark_figure_text: rewriting a YEDDA file
# ---------------------------------------------------------------------

ANN = ('[@Mycologia, Vol. 41#Page-header*]\n'
       '\n'
       '[@QUQO\n'
       'u)\n'
       '\n'
       'Fig. 1. Spores of Amanita nova.#Figure-caption*]\n'
       '\n'
       '[@Spores 8-10 µm.#Description*]\n')

MARKED = ('[@Mycologia, Vol. 41#Page-header*]\n'
          '\n'
          '[@QUQO\n'
          'u)#Figure-text*]\n'
          '\n'
          '[@Fig. 1. Spores of Amanita nova.#Figure-caption*]\n'
          '\n'
          '[@Spores 8-10 µm.#Description*]\n')


@PENDING
def test_splits_a_caption_span() -> None:
    marked, spans = mark_figure_text(ANN)
    assert marked == MARKED
    assert spans == [FigureTextSpan(line=3, text='QUQO\nu)')]


@PENDING
def test_no_blank_line_between() -> None:
    ann = '[@SE\nFig. 4. Conocybe incarnata.#Figure-caption*]\n'
    assert mark_figure_text(ann) == (
        '[@SE#Figure-text*]\n[@Fig. 4. Conocybe incarnata.#Figure-caption*]\n',
        [FigureTextSpan(line=1, text='SE')])


@PENDING
def test_keeps_whitespace_inside_the_brackets() -> None:
    """The YEDDA pattern allows space after ``[@`` and before ``#``;
    it stays where it was."""
    ann = '[@ SE\nFig. 4. Conocybe. #Figure-caption*]'
    assert mark_figure_text(ann)[0] == (
        '[@ SE#Figure-text*]\n[@Fig. 4. Conocybe. #Figure-caption*]')


@PENDING
def test_line_numbers_count_earlier_splits() -> None:
    ann = ('[@ab\n\nFig. 1. Spores.#Figure-caption*]\n'
           '[@cd\nFig. 2. Basidia.#Figure-caption*]\n')
    marked, spans = mark_figure_text(ann)
    assert marked == ('[@ab#Figure-text*]\n\n[@Fig. 1. Spores.#Figure-caption*]\n'
                      '[@cd#Figure-text*]\n[@Fig. 2. Basidia.#Figure-caption*]\n')
    assert [s.line for s in spans] == [1, 4]
    lines = marked.split('\n')
    assert [lines[s.line - 1][:4] for s in spans] == ['[@ab', '[@cd']


@PENDING
def test_only_caption_spans() -> None:
    ann = '[@QUQO\nFig. 1. Spores.#Misc-exposition*]\n'
    assert mark_figure_text(ann) == (ann, [])


@PENDING
def test_leaves_a_file_without_splits_alone() -> None:
    ann = '[@Fig. 1. Spores.#Figure-caption*]\n[@x#Figure-text*]\n'
    assert mark_figure_text(ann) == (ann, [])


@PENDING
def test_is_idempotent() -> None:
    marked, _ = mark_figure_text(ANN)
    assert mark_figure_text(marked) == (marked, [])
