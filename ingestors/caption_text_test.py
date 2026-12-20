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


@pytest.mark.xfail(strict=True, reason='panel pointers (E6-2c)')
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
    'Figs. 1–3 (legend on p. 412).',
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
