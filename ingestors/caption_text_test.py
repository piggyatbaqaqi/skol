"""Tests for ingestors/caption_text.py (E6-2c)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.caption_text import (  # noqa: E402
    CAPTION_LABEL_SET,
    CAPTION_TAG,
    CAPTION_TEXT_ORIGIN,
    caption_layout,
    is_caption_text,
    is_legend_heading,
)
from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)


def _block(text: str, kind: BlockKind = BlockKind.PARAGRAPH) -> Block:
    return Block(kind=kind, text=text, source=SourceSpan(pages=(1,)),
                 assertions=(Assertion(layer='layout', value='page_header',
                                       origin='ocr-layout'),))


def _document(*blocks: Block) -> Document:
    return Document(
        doc_id='dev1', blocks=blocks,
        provenance=Provenance(
            source_kind=SourceKind.SCAN, engine='olmocr',
            engine_version='0', reader='olmocr_reader',
            reader_version='2', recorded_at='2026-12-19T00:00:00Z'))


def _ours(block: Block) -> Tuple[Assertion, ...]:
    return tuple(a for a in block.assertions
                 if a.origin == CAPTION_TEXT_ORIGIN)


@pytest.mark.parametrize('text', [
    'Fig. 1. Amanita nova, basidiomata.',
    'Figs 1–4. Spores.',
    'Figs. 5, 6. Basidia and cystidia.',
    'Figs 7 and 8. Asci.',
    'FIG. 2. Cystidia.',
    'Figure 3: Phylogeny of the genus.',
    'Figures 3–5. Conidiophores.',
    'Fig. 2 Basidiomata of Russula nova (holotype).',
    'Fig. 7A–C. Asci.',
    'Fig. 4 — Conidiophores.',
    'Fig. 9 (left). Hyphae.',
    'Plate IV. Hyphae.',
    'PLATE 12. Spores.',
    'Pl. 2. Spores.',
    'Text-fig. 3. Conidia.',
    'Text-figs 1–3. Conidia.',
    'Abb. 1. Fruchtkörper.',
    'Abbildung 2: Sporen.',
    'Taf. 3. Sporen.',
    'Tafel IV. Sporen.',
    'Lám. 2. Esporas.',
    'Lámina 3. Esporas.',
    'Figura 5. Esporas.',
    'Planche II. Spores.',
    '  Fig. 1. Leading space.',
    # Latin abbreviations (operator, 2026-12-19); not tab., a table.
    'Ic. 3. Agaricus campestris.',
    'Icon. 12. Boletus edulis.',
    'T. 4. Sporae.',
    't. 4. Sporae.',
    'F. 2. Asci.',
    'f. 2. Asci.',
    'fig. 5. Sporae.',
    'Del. 2. Hyphae.',
    'Pict. 3. Sporae.',
    'Imag. 1. Basidia.',
])
def test_captions(text: str) -> None:
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Tab. XII. Fungi.',
    'Tab. 1 Synopsis of Lophiostoma mangrovei and L. asiana',
    'Tab. 1: Xanthones of Dimelaena elevata',
])
def test_tab_is_a_table_not_a_figure(text: str) -> None:
    """Tab. is a table in English, and the operator takes the Latin
    tabula the same way."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Pl. I. Rhizomucor endophyticus. 1. Terminal portion of a sporangiophore.',
    'f. 2. Asci.',
    'T. 4. Sporae.',
    'Fig. 3.\nSpores of the holotype.',
])
def test_captions_the_narrower_rules_keep(text: str) -> None:
    """Roman numerals after a longer opener, Arabic numbers after f.
    and t., and a line break after the delimiter."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'F.L. Tai --- C.K. Lin¹ ---- Liang Pingyen¹ (1893-1973)',
    'T.C. Harrington, sp. nov.',
    'F. C. Smith and T. V. Jones',
    'Fig. 7\nThis species was described by Berkeley and Curtis.',
    'Fig. 1\nBasidiomata perennial, sessile, ungulate.',
    'Figs. 3-4\nSpermogonia and aecia unknown.',
])
def test_initials_and_pointer_lines_are_not_captions(text: str) -> None:
    """f. and t. take only Arabic numbers, so initials (F.L., T.C.)
    don't read as a Roman numeral; a figure number followed straight by
    a line break is a pointer line that olmOCR merged into the next
    paragraph."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Figure 2. A, B. Splanchnonema nolinae: A, ascus; B, ascospores.',
    'Fig. 1. A-F. Amanita nova, basidiomata.',
    'Fig. 1 D. Spores of the holotype.',
    'Fig. 5. A. Spores.',
    'Fig. 3. A section through the pileus.',
    'Plate 1. Nos. 1&2. Spores of the type.',
    'Figs 1--4. Conidia.',
])
def test_captions_with_panels_and_double_hyphens(text: str) -> None:
    """Panel letters after the number and a double-hyphen range still
    leave a caption when text follows; a capital A that starts a
    sentence is not a panel."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 1 D',
    'Fig. 4 A-C',
    'Figs. 1, 2 A, B.',
    'Fig. 1. A-F. Plate 1. Nos. 1&2.',
    'Fig. 1. A-F.\nPlate 1. Nos. 1&2.',
    'Fig. 2. A-G. Plate 2. No 3.',
    'Fig. 3. A-G. Plate 2. Nos. 5&6.',
    'FIGS. 1--4',
    'Figs. 2--7.',
])
def test_panel_pointers_and_double_hyphens_are_bare(text: str) -> None:
    """Panel letters (\"1 D\", \"1. A-F.\") are part of the figure
    reference, and a remainder of further references (\"Plate 1. Nos.
    1&2.\") is still bare: these point at figures from the
    nomenclature."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'No. 3. Spores.',
    'Nos. 1&2. Spores of the type.',
])
def test_no_is_not_a_caption_opener(text: str) -> None:
    """No. and Nos. count only as further references after a figure."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 1.',
    'Fig. 2',
    'Figs. 2-7',
    'Figs 22, 36',
    'Plates 5-6',
    'Fig. 6.',
])
def test_bare_figure_numbers_are_pointers_not_captions(text: str) -> None:
    """Mycotaxon prints "Figs. 2-7" in the nomenclature block to point
    at the figures; a caption has text after its number."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 3 shows the spores.',
    'Figs 1–4 illustrate the variation.',
    'Figure 2 is a phylogeny.',
    'Pl. 2 in Smith (1950) shows the type.',
    'Spores ellipsoid (Fig. 3).',
    'Figures are drawn to scale.',
    'Plate count agar was used.',
    'Figueroa 1998 described it.',
    'Platea 3, Madrid.',
    'Amanita nova Smith, sp. nov.',
    'f. alba Smith, f. nov.',
    'T. viride Pers.',
    'F. velutipes (Curtis) Singer',
    'Tab. 2 gives the measurements.',
    'Delimitation 3. of the genus',
    '',
])
def test_not_captions(text: str) -> None:
    assert not is_caption_text(text)


# ---------------------------------------------------------------------
# R1-R8: olmOCR's missed captions (operator review, 2026-12-20)
# ---------------------------------------------------------------------


@pytest.mark.parametrize('text', [
    'Fig. 2, Grifola sordulenta: Microscopic cultural features.',
    'Fig. 7, Aspects of the mats of several polypores.',
    'Figs. 10-13, Boletus queletii var. discolor AH 15022; 10 and 12: '
    'spores under SEM',
    'Figs. 1–8, Karlingia chitinophila. Figs. 1, 2, spherical zoospores.',
    'Fig. 1. A, Periconia circinata showing circinate conidiophores.',
    'Fig. 3. A-D, G, H, Piptarthron crassisporum. A. Conidiogenesis.',
    'Fig. 2, A. Typical spherical oogonium with long, coiled stalk.',
])
def test_r1_a_comma_then_a_capital(text: str) -> None:
    """R1: after the figure number or its panels, a comma and a
    capitalised word open the caption, as a delimiter does."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 3, which shows the spores, is from the holotype.',
    'Figs. 2, 3',
    'Fig. 3, Plate 2.',
    'Fig. 1. A, B',
])
def test_r1_keeps_prose_and_bare_references_out(text: str) -> None:
    """A lower-case word after the comma is prose; a comma before a
    further reference or a panel list leaves it bare."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 2. a) Hyphodontiella hauerslevii. Subicular hyphae.',
    'Fig. 1. a) The fall coccora Amanita calyptroderma. b) The spring.',
])
def test_r2_a_panel_letter_closed_by_a_parenthesis(text: str) -> None:
    """R2: "a)" is a panel letter, like "a."."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', ['Fig. 2. a)', '(Fig. 1 D)'])
def test_r2_bare_panels_stay_bare(text: str) -> None:
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Figs. 5a, b. Top and base from the same primordium.',
    'Figs. 14a, b. Well-developed metablemas cover the pileus.',
    'Fig.1 a and b. Basidiospores of Cortinarius aurora.',
    'Figs. 1 + 2. Neoheppia brasiliensis, isotype.',
    'Figs. 1, 2, and 3: terminal sporangia, figures 2 and 3 showing '
    'proliferation.',
])
def test_r3_panel_and_list_joins(text: str) -> None:
    """R3: panels joined by a comma or "and" ("5a, b", "1 a and b"),
    figures joined by "+", and a list ending ", and 3"."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Figs. 5a, b',
    'Figs. 1 + 2',
    'Figs. 1, 2, and 3',
])
def test_r3_bare_joins_stay_bare(text: str) -> None:
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. A. Young vegetative thallus of O. Schenkiana in Spirogyra cell.',
    'Figs. a - j. a - c Lanzia phaeoparaphysis (from holotype): a. '
    'apothecial structure',
    'Figs. k - m. k. Ciboria cfr. betulae (from HMAS 61869)',
    'Figure. Candelabrochaete adnata. A1, basal hypha; B1, cystidia.',
    'Figure 1) P. megasperma (kale isolate) showing sympodial arrangement.',
])
def test_r4_letters_for_numbers_and_no_number(text: str) -> None:
    """R4: a whole figure word (not an abbreviation) may number its
    figures with letters ("Fig. A.", "Figs. a - j."); "Figure." may
    have no number at all; ")" may close the number."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. A',
    'Figs. a - j',
    'Figure.',
    'Figure 1)',
    'F. A. Smith, sp. nov.',
    'T. A. Jones and F. B. Smith',
    'Pl. A. Smith described it.',
    'Figures are drawn to scale.',
])
def test_r4_keeps_initials_and_bare_letters_out(text: str) -> None:
    """Letters number figures only after whole words: initials after
    f., t. and Pl. stay names."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 22 (legend on p. 413).',
    'Figs. 1–3 (legend on p. 412).',
    'Figs. 12 & 13 (legend on p. 412).',
    'Fig. 3 (legend on page 434)',
    'Figs. 10–15 (Legend on p. 128).',
])
def test_r5_a_stub_that_points_at_its_legend(text: str) -> None:
    """R5: a figure page's title, "(legend on p. N)", is a caption.
    Narrowed (operator, 2026-12-20): only a parenthesis that mentions
    the legend counts as caption text."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 9 (left).',
    'Figs. 2-7 (holotype)',
    'Fig. 3 (see p. 12).',
    'Fig. 4 (A-C).',
])
def test_r5_other_parentheses_stay_bare(text: str) -> None:
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Plate 1\na. Crepidotus mollis\n   Switzerland: Jura, Bolcourt',
    'Plate 3\na. Crepidotus applanatus var. applanatus',
    'Fig. 2\nA. Spores. B. Basidia.',
    'Fig. 4\na) Basidiospores; b) basidia.',
])
def test_r6_a_line_break_then_a_panel_label(text: str) -> None:
    """R6: after a figure number and a line break, a line that opens
    with a panel label ("a.", "A.", "a)") is the caption's first
    panel, not the next paragraph."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Fig. 1\nBasidiomata perennial, sessile, ungulate.',
    'Fig. 7\nA species described by Berkeley and Curtis.',
    'Plate 1\na',
])
def test_r6_other_line_breaks_stay_pointers(text: str) -> None:
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Colour plate 1. Phlebopus portentosus. Coll. Jarvio 1150.',
    'Color plate 2. Phyllobotellus chloephorus.',
    'Photo 10: Navisporus floccosus JV1008/30.',
    'Photo 1: Fomitiporia apiahyna JV1008/113 on living sabal palm.',
    'Carte 1. Répartition et dates des observations de Pluteus fenzlii.',
])
def test_r7_more_figure_words(text: str) -> None:
    """R7: "Colour plate" (or "Color plate"), "Photo" and the French
    "Carte" (a map)."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Photo A. H. Smith.',
    'Photo 3 shows the habitat.',
    'Photos were taken with a Nikon camera.',
    'Photographs by the author.',
    'Carte 2',
    'Colour plate 4',
])
def test_r7_keeps_credits_and_prose_out(text: str) -> None:
    """A photographer's credit has initials, not a number; the
    pointer and prose rules apply to the new words too."""
    assert not is_caption_text(text)


@pytest.mark.parametrize('text', [
    'a. basidioma; b. basidiospores. Scale bars: a = 10 mm; b-e = 10 µm.',
    'Scale bars: A = 5 mm; B-D = 10 µm.',
    '(Bars = 1 cm and 2 mm respectively)',
    'a. Spores; b. section of pileipellis; c. basidia (bar = 10 μm).',
    'Generative hyphae with thickened walls. Bar= 10 \\( \\mu \\)m.',
    'Spores and basidia. Scale bar 10 µm.',
    'D: cylindro-clavate caulocystidia (400×); bars a, b = 20 µm.',
])
def test_r8_a_scale_bar_marks_a_caption(text: str) -> None:
    """R8: a scale-bar statement anywhere in the text.  In hand-v2
    (2026-12-20) 509 of the 516 blocks with one are Figure-caption,
    and the other 7 are captions olmOCR merged into a paragraph."""
    assert is_caption_text(text)


@pytest.mark.parametrize('text', [
    'Spores 8–10 µm, with a bar-shaped apiculus.',
    'Collected near Bar Harbor, Maine.',
    'Barcodes = ITS sequences deposited in GenBank.',
    'The crossbars are 2 µm apart.',
    'Bars of the hymenophore are absent.',
])
def test_r8_keeps_other_bars_out(text: str) -> None:
    """Only a bar with a measure (= or :, or "scale bar" and a
    number) marks a caption."""
    assert not is_caption_text(text)


def test_caption_blocks_get_a_figure_caption_assertion() -> None:
    document = caption_layout(_document(
        _block('Fig. 1. Spores.'), _block('Fig. 3 shows spores.'),
        _block('Amanita nova')))
    assert [_ours(b) for b in document.blocks] == [
        (Assertion(layer='layout', value=CAPTION_TAG,
                   origin=CAPTION_TEXT_ORIGIN,
                   label_set=CAPTION_LABEL_SET),), (), ()]


def test_any_block_kind_is_considered() -> None:
    document = caption_layout(_document(
        _block('Fig. 1. Spores.', BlockKind.LIST_ITEM),
        _block('Fig. 2. Asci.', BlockKind.CAPTION)))
    assert [len(_ours(b)) for b in document.blocks] == [1, 1]


def test_other_assertions_and_the_text_are_kept() -> None:
    original = _block('Fig. 1. Spores.')
    block = caption_layout(_document(original)).blocks[0]
    assert original.assertions[0] in block.assertions
    assert (block.text, block.kind, block.source) == (
        original.text, original.kind, original.source)


def test_the_pass_is_idempotent() -> None:
    once = caption_layout(_document(_block('Fig. 1. Spores.')))
    assert caption_layout(once) == once


def test_the_input_document_is_unchanged() -> None:
    document = _document(_block('Fig. 1. Spores.'))
    caption_layout(document)
    assert _ours(document.blocks[0]) == ()


def test_the_tag_is_a_hand_v2_layout_tag() -> None:
    from skol_classifier.label_set import load_label_set
    layout = load_label_set(CAPTION_LABEL_SET).projections['layout'].members
    assert CAPTION_TAG in layout


# ---------------------------------------------------------------------
# R9: figure-legend section headings are captions (operator,
# 2026-12-20: they are about illustrations; being a heading is position)
# ---------------------------------------------------------------------

# From the hand files (2026-12-20), and the usual variants.
LEGEND_HEADINGS = [
    'EXPLANATION OF FIGURES',
    'EXPLANATION OF FIGURES *',
    'FIGURE LEGENDS',
    'Legends to Figures 1-25, 41—48',
    'Legends to Plates 1-3 (pages 77-79)',
    'Legends to Figures 1-12 (on pages 435—446)',
    'Explanation of Plates',
    'EXPLANATION OF PLATE I',
    'Explanation of the figures',
    'Legend to Figure 3',
    'Legends for the figures.',
    'Captions to text-figures',
    'Plate legends',
    'EXPLANATION OF FIGURES\nFig. 1. Spores of the holotype.',
]

NOT_LEGEND_HEADINGS = [
    'Explanation of the figures follows the discussion.',
    'Legends to the species are given in Table 2.',
    'Figure legends are on p. 412.',
    'Legend: ● new localities, ▲ published records.',
    'Legend',
    'EXPLANATION',
    'The explanation of figures 3-5 is below.',
    'Fig. 1. Spores.',
    '',
]

PENDING_R9 = pytest.mark.xfail(strict=True, raises=NotImplementedError,
                               reason='is_legend_heading not implemented')


@PENDING_R9
@pytest.mark.parametrize('text', LEGEND_HEADINGS)
def test_legend_headings(text: str) -> None:
    """A heading alone, with its figure numbers or a parenthesis, or on
    its own first line above the captions."""
    assert is_legend_heading(text)


@PENDING_R9
@pytest.mark.parametrize('text', NOT_LEGEND_HEADINGS)
def test_not_legend_headings(text: str) -> None:
    """Prose that starts the same way, a map's key, and the bare words
    without "of/to figures"."""
    assert not is_legend_heading(text)


@pytest.mark.xfail(strict=True, reason='R9 not implemented yet')
@pytest.mark.parametrize('text', LEGEND_HEADINGS)
def test_r9_legend_headings_are_captions(text: str) -> None:
    assert is_caption_text(text)


@pytest.mark.parametrize('text', NOT_LEGEND_HEADINGS)
def test_r9_keeps_prose_and_map_keys_out(text: str) -> None:
    """Fig. 1. Spores. is a caption on its own account."""
    assert is_caption_text(text) == (text == 'Fig. 1. Spores.')
