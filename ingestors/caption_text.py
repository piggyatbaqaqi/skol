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
from typing import List

from ingestors.document_model import Assertion, Block, Document

# The origin of the assertions this pass adds.
CAPTION_TEXT_ORIGIN = 'caption-text'
# The tag it asserts, and the label set the tag is from.
CAPTION_TAG = 'Figure-caption'
CAPTION_LABEL_SET = 'hand-v2'

# Whole words, followed by a full stop or a space.
_WORDS = (r'text-figs?|figs?|figures?|figura|plates?|planche|abbildung'
          r'|tafel|l[aá]mina')
# Abbreviations, which need their full stop.  The Latin ones (operator,
# 2026-12-19): ic., icon., t., f., fig., del., pict., imag.  Not tab.,
# which is a table in English, and the Latin tabula is taken the same.
_ABBREVIATIONS = r'pl|abb|taf|l[aá]m|icon|ic|del|pict|imag'
# One-letter abbreviations take only Arabic numbers, so initials
# ("F.L. Tai", "T.C. Harrington") don't read as a Roman numeral.
_LETTERS = r't|f'

# Words that number only with Arabic figures, so a photographer's
# credit ("Photo A. H. Smith.") stays a credit.
_ARABIC_WORDS = r'photos?|carte'


# A range's dash: a hyphen, en or em dash, or a double hyphen ("1--4").
_DASH = r'(?:--|[-–—])'


def _figures(item: str) -> str:
    """A figure list: items, ranges (``1-4``, ``7A-C``) and lists
    (``5, 6``, ``7 and 8``)."""
    one = r'(?:' + item + r')(?![A-Za-z])'
    span = (one + r'(?:\s*' + _DASH + r'\s*(?:' + one
            + r'|[A-Za-z](?![A-Za-z])))?')
    joins = r'(?:,\s*(?:and|et|und|y)|,|&|\+|and|et|und|y)'
    return span + r'(?:\s*' + joins + r'\s*' + span + r')*'


# A number with an optional letter, or a Roman numeral.
_ANY_ITEM = r'\d+[A-Za-z]?|[IVXLC]+'
_ARABIC_ITEM = r'\d+[A-Za-z]?'
# Whole figure words may number with a letter too ("Fig. A.", "Figs.
# a - j."); abbreviations may not, so "Pl. A. Smith" stays a name.
_WORD_ITEM = _ANY_ITEM + r'|[A-Za-z]'
_OPENER = re.compile(
    r'\s*(?:(?i:' + _WORDS + r'|colou?r\s+plates?)(?:\.\s*|\s+)'
    + _figures(_WORD_ITEM)
    + r'|(?i:' + _ABBREVIATIONS + r')\.\s*' + _figures(_ANY_ITEM)
    + r'|(?i:' + _ARABIC_WORDS + r')(?:\.\s*|\s+)'
    + _figures(_ARABIC_ITEM)
    + r'|(?i:' + _LETTERS + r')\.\s*' + _figures(_ARABIC_ITEM) + r')')

# "Figure." with no number, before its caption text.
_UNNUMBERED = re.compile(r'\s*(?i:figure)\.\s+[A-Z]')

# A scale-bar statement: "Bar = 10 µm", "Bars= 2 cm", "Scale bars: A =
# 5 mm", "bars a, b = 20 µm", "Scale bar 10 µm".  509 of the 516 hand
# blocks with one are captions (hand-v2, 2026-12-20).
_SCALE_BAR = re.compile(
    r'(?i:\b(?:scale\s+)?bars?\b\s*'
    r'(?:[a-z](?![a-z])(?:\s*(?:[-–,]|and)\s*[a-z](?![a-z]))*\s*)?[=:]'
    r'|\bscale\s+bars?\s*\d)')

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
    r'[.,;]?\s*(?:(?i:' + _WORDS + r'|nos?)(?:\.\s*|\s+)'
    r'|(?i:' + _ABBREVIATIONS + r')\.\s*)' + _figures(_ANY_ITEM))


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
    raise NotImplementedError


def is_caption_text(text: str) -> bool:
    """Whether ``text`` reads like a figure caption: it opens like one,
    or it states a scale bar."""
    if _SCALE_BAR.search(text) or _UNNUMBERED.match(text):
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
        if 'legend' in parenthesis.group().lower():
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
