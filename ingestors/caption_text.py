"""
Figure captions recognised by their text (E6-2c, Trello 7X6dRSXV).

olmOCR has no caption role and gives no boxes, so 1,270 hand captions
come out as paragraphs; Docling misses 54.  Captions open with a
typographic formula ("Fig. 1.", "Figs 1-4.", "Plate IV.", "Abb. 2.",
"Lam. 3.", and the Latin "t.", "f.", "ic.", "icon.", "del.", "pict.",
"imag."; not "tab.", a table), which is the same for every taxon.  This pass adds a
``layout`` assertion ``Figure-caption`` from its own origin to every
block that opens that way, on top of E6-2a's engine roles.  It returns
a new document and writes nothing.

An in-text reference that starts a paragraph ("Fig. 3 shows ...") is
not a caption: after the figure number a caption has a delimiter or a
capitalised word.  Nor is a bare figure number ("Figs. 2-7", "Fig. 1."),
which Mycotaxon prints in the nomenclature block to point at the
figures: a caption has text after its number, its panel letters
("Fig. 1. A-F.") and any further references ("Plate 1. Nos. 1&2.").
Nor is a figure number
followed straight by a line break, a pointer line that olmOCR merged
into the next paragraph, unless the next line opens with a panel label
("Plate 1⏎a. Crepidotus mollis").

From olmOCR's missed captions (operator review, 2026-12-20): a comma
and a capital may open the caption ("Fig. 2, Grifola sordulenta:");
")" closes a number or panel ("Fig. 2. a) Hyphodontiella"); panels and
figures join with "," "and" "+" (", and 3"); whole figure words may
number with letters ("Fig. A.") and "Figure." may have none; "(legend
on p. N)" stubs are captions; "Colour plate", "Photo" and "Carte" are
figure words; and a scale-bar statement anywhere ("Bars = 10 µm")
marks a caption.
"""
from __future__ import annotations

import dataclasses
import re
from typing import List, Tuple

from ingestors.document_model import Assertion, Block, Document

# The origin of the assertions this pass adds.
CAPTION_TEXT_ORIGIN = 'caption-text'
# The tag it asserts, and the label set the tag is from.
CAPTION_TAG = 'Figure-caption'
CAPTION_LABEL_SET = 'hand-v2'

# ---------------------------------------------------------------------
# The vocabulary, as tables.  Every entry is plain text, matched without
# regard to case; a space matches any run of white space.  To add a
# language, add its words to the tables (with a source example in the
# tests); nothing else needs to change.
# ---------------------------------------------------------------------

# Whole figure words, followed by a full stop or a space.  They may
# number with Arabic or Roman numerals, or a letter ("Fig. A.").
FIGURE_WORDS = (
    'text-fig', 'text-figs', 'fig', 'figs', 'figure', 'figures',
    'figura', 'plate', 'plates', 'colour plate', 'colour plates',
    'color plate', 'color plates', 'planche', 'abbildung', 'tafel',
    'lamina', 'lámina',
)

# Abbreviations, which need their full stop, and number with Arabic or
# Roman numerals but not a letter, so "Pl. A. Smith" stays a name.  The
# Latin ones (operator, 2026-12-19): ic., icon., t., f., fig., del.,
# pict., imag.  Not tab., which is a table in English, and the Latin
# tabula is taken the same.
FIGURE_ABBREVIATIONS = (
    'pl', 'abb', 'taf', 'lam', 'lám', 'icon', 'ic', 'del', 'pict', 'imag',
)

# Words that number only with Arabic figures, so a photographer's
# credit ("Photo A. H. Smith.") stays a credit.
ARABIC_FIGURE_WORDS = ('photo', 'photos', 'carte')

# Words that may stand without a number before the caption text
# ("Figure. Candelabrochaete adnata.").
UNNUMBERED_FIGURE_WORDS = ('figure',)

# One-letter abbreviations, which need their full stop and take only
# Arabic numbers, so initials ("F.L. Tai", "T.C. Harrington") don't
# read as a Roman numeral.
LETTER_ABBREVIATIONS = ('t', 'f')

# Words that join figure numbers in a list ("7 and 8", "7 et 8").
LIST_JOINERS = ('and', 'et', 'und', 'y')

# Words that may follow the first reference as a further one ("Plate
# 1. Nos. 1&2."), never as an opener.
FURTHER_REFERENCE_WORDS = ('no', 'nos')

# A parenthesis after the figure number that holds one of these makes a
# figure page's title a caption: "Fig. 22 (legend on p. 413)."
LEGEND_POINTER_WORDS = ('legend',)

# A figure-legend section heading: a noun, a link, an optional article
# and an object ("EXPLANATION OF FIGURES", "Legends to the plates"), or
# a whole phrase ("FIGURE LEGENDS").  Figure numbers, a parenthesis and
# punctuation may follow on the same line.
LEGEND_HEADING_NOUNS = (
    'explanation', 'explanations', 'legend', 'legends', 'caption',
    'captions',
)
LEGEND_HEADING_LINKS = ('of', 'to', 'for')
LEGEND_HEADING_ARTICLES = ('the',)
LEGEND_HEADING_OBJECTS = (
    'figure', 'figures', 'plate', 'plates', 'illustration',
    'illustrations', 'text-figure', 'text-figures',
)
LEGEND_HEADING_PHRASES = (
    'figure legend', 'figure legends', 'plate legend', 'plate legends',
)

# A scale-bar statement ("Bar = 10 µm", "Scale bars: A = 5 mm").
SCALE_BAR_WORDS = ('bar', 'bars')
SCALE_BAR_PREFIXES = ('scale',)


def _alternation(words: Tuple[str, ...]) -> str:
    """A case-insensitive alternation of ``words``, longest first so a
    word never loses to its own prefix; spaces match white space."""
    ordered = sorted(set(words), key=lambda w: (-len(w), w))
    return r'(?i:' + '|'.join(re.escape(w).replace(r'\ ', r'\s+')
                              for w in ordered) + r')'


_WORDS = _alternation(FIGURE_WORDS)
_ABBREVIATIONS = _alternation(FIGURE_ABBREVIATIONS)
_ARABIC_WORDS = _alternation(ARABIC_FIGURE_WORDS)
_LETTERS = _alternation(LETTER_ABBREVIATIONS)
_JOINERS = _alternation(LIST_JOINERS)


# A range's dash: a hyphen, en or em dash, or a double hyphen ("1--4").
_DASH = r'(?:--|[-–—])'


def _figures(item: str) -> str:
    """A figure list: items, ranges (``1-4``, ``7A-C``) and lists
    (``5, 6``, ``7 and 8``)."""
    one = r'(?:' + item + r')(?![A-Za-z])'
    span = (one + r'(?:\s*' + _DASH + r'\s*(?:' + one
            + r'|[A-Za-z](?![A-Za-z])))?')
    joins = r'(?:,\s*' + _JOINERS + r'|,|&|\+|' + _JOINERS + r')'
    return span + r'(?:\s*' + joins + r'\s*' + span + r')*'


# A number with an optional letter, or a Roman numeral.
_ANY_ITEM = r'\d+[A-Za-z]?|[IVXLC]+'
_ARABIC_ITEM = r'\d+[A-Za-z]?'
# Whole figure words may number with a letter too ("Fig. A.", "Figs.
# a - j."); abbreviations may not, so "Pl. A. Smith" stays a name.
_WORD_ITEM = _ANY_ITEM + r'|[A-Za-z]'
_OPENER = re.compile(
    r'\s*(?:' + _WORDS + r'(?:\.\s*|\s+)' + _figures(_WORD_ITEM)
    + r'|' + _ABBREVIATIONS + r'\.\s*' + _figures(_ANY_ITEM)
    + r'|' + _ARABIC_WORDS + r'(?:\.\s*|\s+)' + _figures(_ARABIC_ITEM)
    + r'|' + _LETTERS + r'\.\s*' + _figures(_ARABIC_ITEM) + r')')

# "Figure." with no number, before its caption text.
_UNNUMBERED = re.compile(r'\s*' + _alternation(UNNUMBERED_FIGURE_WORDS)
                         + r'\.\s+[A-Z]')

# A scale-bar statement: "Bar = 10 µm", "Bars= 2 cm", "Scale bars: A =
# 5 mm", "bars a, b = 20 µm", "Scale bar 10 µm".  509 of the 516 hand
# blocks with one are captions (hand-v2, 2026-12-20).
_BAR = (r'\b(?:' + _alternation(SCALE_BAR_PREFIXES) + r'\s+)?'
        + _alternation(SCALE_BAR_WORDS) + r'\b')
_SCALE_BAR = re.compile(
    _BAR + r'\s*(?i:[a-z](?![a-z])(?:\s*(?:[-–,]|' + _JOINERS + r')\s*[a-z](?![a-z]))*'
    r'\s*)?[=:]'
    r'|\b' + _alternation(SCALE_BAR_PREFIXES) + r'\s+'
    + _alternation(SCALE_BAR_WORDS) + r'\s*\d')

# A figure-legend section heading, then figure numbers (Arabic or upper-
# case Roman), punctuation and a parenthesis on the rest of its line.
_LEGEND_HEADING = re.compile(
    r'\s*(?:' + _alternation(LEGEND_HEADING_NOUNS) + r'\s+'
    + _alternation(LEGEND_HEADING_LINKS) + r'\s+(?:'
    + _alternation(LEGEND_HEADING_ARTICLES) + r'\s+)?'
    + _alternation(LEGEND_HEADING_OBJECTS)
    + r'|' + _alternation(LEGEND_HEADING_PHRASES) + r')(?![A-Za-z])'
    r'(?:[^\S\n]|\d|[IVXLC]+\b|[-–—,;.:&*]|'
    + _JOINERS + r'(?![A-Za-z]))*'
    r'(?:\([^)\n]*\))?[^\S\n]*[.:*]*[^\S\n]*(?:\n|$)')
_LEGEND_POINTER = re.compile(r'\b' + _alternation(LEGEND_POINTER_WORDS)
                             + r'\b')

# A line break after the figure number, then a panel label.
_PANEL_LINE = re.compile(r'[ \t]*\n\s*[A-Za-z][.)]\s+\S')
# An optional parenthesis after the figures: "Fig. 9 (left). Hyphae."
_PARENTHESIS = re.compile(r'\s*\([^)]*\)')
# Panel letters after a figure number ("1 D", "1. A-F.", "2 A, B."): part
# of the reference only when punctuation or the end follows, so the A
# of "Fig. 3. A section ..." starts the caption text instead.
_PANEL = r'[A-Za-z](?:\s*' + _DASH + r'\s*[A-Za-z])?'
_PANELS = re.compile(r'[.,]?\s*' + _PANEL
                     + r'(?:\s*(?:,|and)\s*' + _PANEL + r')*'
                     r'(?=\s*(?:[.,;:)]|$))')
# A further reference after the first ("Plate 1.", "Nos. 1&2."); No.
# and Nos. count only here, never as an opener.
_REFERENCE = re.compile(
    r'[.,;]?\s*(?:(?:' + _WORDS + r'|'
    + _alternation(FURTHER_REFERENCE_WORDS) + r')(?:\.\s*|\s+)'
    r'|' + _ABBREVIATIONS + r'\.\s*)' + _figures(_ANY_ITEM))


def _references_end(text: str, start: int) -> int:
    """Where the panels and further references from ``start`` end."""
    while True:
        for pattern in (_PANELS, _REFERENCE):
            found = pattern.match(text, start)
            if found is not None and found.end() > start:
                start = found.end()
                break
        else:
            return start


# What may follow the figure number in a caption.
_DELIMITERS = frozenset('.:-–—)')


def is_legend_heading(text: str) -> bool:
    """Whether ``text`` is the heading of a figure-legend section
    ("EXPLANATION OF FIGURES", "FIGURE LEGENDS", "Legends to Figures
    1-12 (on pages 435-446)"), alone or on its own first line.  The
    operator ruled (2026-12-20) that such a heading is a caption: it
    is about illustrations, and that it is a heading is position."""
    return _LEGEND_HEADING.match(text) is not None


def is_caption_text(text: str) -> bool:
    """Whether ``text`` reads like a figure caption: it opens like one,
    it states a scale bar, or it heads a section of legends."""
    if (_SCALE_BAR.search(text) or _UNNUMBERED.match(text)
            or is_legend_heading(text)):
        return True
    match = _OPENER.match(text)
    if match is None:
        return False
    rest = text[match.end():]
    if re.match(r'[ \t]*\n', rest):
        # A pointer line merged into the next paragraph, unless the
        # next line opens with a panel label.
        return _PANEL_LINE.match(rest) is not None
    parenthesis = _PARENTHESIS.match(rest)
    if parenthesis is not None:
        if _LEGEND_POINTER.search(parenthesis.group()):
            return True     # a figure page's title: "(legend on p. 4)"
        rest = rest[parenthesis.end():]
    rest = rest[_references_end(rest, 0):].lstrip()
    if not any(char.isalnum() for char in rest):
        return False    # a bare figure number points at a figure
    if rest[0] == ',':
        return rest[1:].lstrip()[:1].isupper()
    return rest[0] in _DELIMITERS or rest[0].isupper()


def caption_layout(document: Document) -> Document:
    """``document`` with a ``Figure-caption`` layout assertion from
    ``CAPTION_TEXT_ORIGIN`` on every block whose text opens like a
    caption.  Earlier assertions from this origin are replaced."""
    blocks: List[Block] = []
    for block in document.blocks:
        kept = tuple(a for a in block.assertions
                     if a.origin != CAPTION_TEXT_ORIGIN)
        if is_caption_text(block.text):
            kept += (Assertion(layer='layout', value=CAPTION_TAG,
                               origin=CAPTION_TEXT_ORIGIN,
                               label_set=CAPTION_LABEL_SET),)
        blocks.append(dataclasses.replace(block, assertions=kept))
    return dataclasses.replace(document, blocks=tuple(blocks))
