"""
Figure captions recognised by their text (E6-2c, Trello 7X6dRSXV).

olmOCR has no caption role and gives no boxes, so 1,270 hand captions
come out as paragraphs; Docling misses 54.  Captions open with a
typographic formula ("Fig. 1.", "Figs 1-4.", "Plate IV.", "Abb. 2.",
"Lam. 3.", and the Latin "t.", "tab.", "f.", "ic.", "icon.", "del.",
"pict.", "imag."), which is the same for every taxon.  This pass adds a
``layout`` assertion ``Figure-caption`` from its own origin to every
block that opens that way, on top of E6-2a's engine roles.  It returns
a new document and writes nothing.

An in-text reference that starts a paragraph ("Fig. 3 shows ...") is
not a caption: after the figure number a caption has a delimiter, a
capitalised word, or nothing.
"""
from __future__ import annotations

from ingestors.document_model import Document

# The origin of the assertions this pass adds.
CAPTION_TEXT_ORIGIN = 'caption-text'
# The tag it asserts, and the label set the tag is from.
CAPTION_TAG = 'Figure-caption'
CAPTION_LABEL_SET = 'hand-v2'


def is_caption_text(text: str) -> bool:
    """Whether ``text`` opens like a figure caption."""
    raise NotImplementedError


def caption_layout(document: Document) -> Document:
    """``document`` with a ``Figure-caption`` layout assertion from
    ``CAPTION_TEXT_ORIGIN`` on every block whose text opens like a
    caption.  Earlier assertions from this origin are replaced."""
    raise NotImplementedError
