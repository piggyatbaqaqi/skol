"""
Engine roles as layout assertions (E6-2a, Trello BxEEgIpA).

The layout filter's first pass takes what the OCR engines already get
right.  Docling names page headers (recall 0.97 against hand-v2),
captions (precision 0.96) and tables; olmOCR names tables and leaves
page headers out of its text.  This pass turns each engine's roles into
``layout`` assertions carrying label-set tags, from its own origin, so
later passes (E6-2b-d) can add to them or override them.  It returns a
new document and writes nothing.

Docling's ``document_index`` is deliberately unmapped: 21 of its 28
such blocks in the hand set are keys, not tables of contents (E6-2d
decides).

``is_masthead`` marks first-page masthead lines (ISSN, copyright), which
Docling calls page headers and the hand set calls ``Misc-exposition``;
the agreement report scores Page-header with and without them, and
E6-3c decides which is right.
"""
from __future__ import annotations

from typing import Dict, Mapping

from ingestors.document_model import Block, Document

# The origin of the assertions this pass adds.
ENGINE_ROLE_ORIGIN = 'engine-role'
# The label set whose tags the role tables name.
ROLE_LABEL_SET = 'hand-v2'

# Engine role -> hand-v2 layout tag, per engine (the reader's ENGINE).
DOCLING_ROLE_TAGS: Dict[str, str] = {}
OLMOCR_ROLE_TAGS: Dict[str, str] = {}
ENGINE_ROLE_TAGS: Dict[str, Mapping[str, str]] = {}


def role_tags_for(engine: str) -> Mapping[str, str]:
    """The role table for ``engine``.

    Raises:
        ValueError: when the engine has no role table.
    """
    raise NotImplementedError


def engine_layout(document: Document,
                  role_tags: Mapping[str, str] | None = None) -> Document:
    """``document`` with a ``layout`` assertion from
    ``ENGINE_ROLE_ORIGIN`` on every block whose engine role maps to a
    tag.  ``role_tags`` defaults to the table for the document's
    engine.  Earlier assertions from this origin are replaced."""
    raise NotImplementedError


def is_masthead(block: Block, first_page: int) -> bool:
    """Whether ``block`` is a masthead line: on ``first_page`` and
    carrying an ISSN or a copyright notice."""
    raise NotImplementedError


def first_page(document: Document) -> int:
    """The lowest PDF page any block of ``document`` is on (1 when no
    block names a page)."""
    raise NotImplementedError
