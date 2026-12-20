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
capitalised word.  Neither is a bare figure number ("Figs. 2-7",
"Fig. 1."), which Mycotaxon prints in the nomenclature block to point
at the figures: a caption has text after its number.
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
_ABBREVIATIONS = r'pl|abb|taf|l[aá]m|icon|ic|t|f|del|pict|imag'
# One figure: a number with an optional letter, or a Roman numeral.
_ITEM = r'(?:\d+[A-Za-z]?|[IVXLC]+)(?![A-Za-z])'
_RANGE = _ITEM + r'(?:\s*[-–—]\s*(?:' + _ITEM + r'|[A-Za-z](?![A-Za-z])))?'
_LIST = (_RANGE + r'(?:\s*(?:,|&|and|et|und|y)\s*' + _RANGE + r')*')
_OPENER = re.compile(
    r'\s*(?:(?i:' + _WORDS + r')(?:\.\s*|\s+)'
    r'|(?i:' + _ABBREVIATIONS + r')\.\s*)'
    + _LIST + r'(?:\s*\([^)]*\))?')
# What may follow the figure number in a caption.
_DELIMITERS = frozenset('.:-–—')


def is_caption_text(text: str) -> bool:
    """Whether ``text`` opens like a figure caption."""
    match = _OPENER.match(text)
    if match is None:
        return False
    rest = text[match.end():].lstrip()
    if not any(char.isalnum() for char in rest):
        return False    # a bare figure number points at a figure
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
