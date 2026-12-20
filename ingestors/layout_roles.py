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

import dataclasses
import re
from typing import Dict, FrozenSet, List, Mapping, Optional

from ingestors.document_model import Assertion, Block, Document
from ingestors.layout_agreement import engine_role

# The origin of the assertions this pass adds.
ENGINE_ROLE_ORIGIN = 'engine-role'
# The label set whose tags the role tables name.
ROLE_LABEL_SET = 'hand-v2'

# Engine role -> hand-v2 layout tag, per engine (the reader's ENGINE).
DOCLING_ROLE_TAGS: Dict[str, str] = {
    'page_header': 'Page-header',
    'page_footer': 'Page-header',
    'caption': 'Figure-caption',
    'table': 'Table',
}
OLMOCR_ROLE_TAGS: Dict[str, str] = {
    'table': 'Table',
}
ENGINE_ROLE_TAGS: Dict[str, Mapping[str, str]] = {
    'docling': DOCLING_ROLE_TAGS,
    'olmocr': OLMOCR_ROLE_TAGS,
}

# An ISSN or a copyright notice.  Only the ISSN keyword counts, not a
# bare NNNN-NNNN number, which a hyphenated year range also matches.
_MASTHEAD = re.compile(
    r'\bISSN\b|©|\bcopyright\b|\(c\)\s*\d{4}', re.IGNORECASE)


def role_tags_for(engine: str) -> Mapping[str, str]:
    """The role table for ``engine``.

    Raises:
        ValueError: when the engine has no role table.
    """
    try:
        return ENGINE_ROLE_TAGS[engine]
    except KeyError:
        raise ValueError(f'no role table for engine {engine!r}') from None


def engine_layout(document: Document,
                  role_tags: Optional[Mapping[str, str]] = None
                  ) -> Document:
    """``document`` with a ``layout`` assertion from
    ``ENGINE_ROLE_ORIGIN`` on every block whose engine role maps to a
    tag.  ``role_tags`` defaults to the table for the document's
    engine.  Earlier assertions from this origin are replaced.

    Raises:
        ValueError: when ``role_tags`` is omitted and the document's
            engine has no role table.
    """
    if role_tags is None:
        role_tags = role_tags_for(document.provenance.engine)
    blocks: List[Block] = []
    for block in document.blocks:
        kept = tuple(a for a in block.assertions
                     if a.origin != ENGINE_ROLE_ORIGIN)
        tag = role_tags.get(engine_role(block))
        if tag is not None:
            kept += (Assertion(layer='layout', value=tag,
                               origin=ENGINE_ROLE_ORIGIN,
                               label_set=ROLE_LABEL_SET),)
        blocks.append(dataclasses.replace(block, assertions=kept))
    return dataclasses.replace(document, blocks=tuple(blocks))


def block_pages(block: Block) -> FrozenSet[int]:
    """The PDF pages ``block`` is on, from its source's pages and its
    boxes (Docling records pages only in boxes)."""
    return frozenset(block.source.pages) | frozenset(
        box.page for box in block.source.boxes)


def is_masthead(block: Block, first_page: int) -> bool:
    """Whether ``block`` is a masthead line: on ``first_page`` and
    carrying an ISSN or a copyright notice."""
    return (first_page in block_pages(block)
            and _MASTHEAD.search(block.text) is not None)


def first_page(document: Document) -> int:
    """The lowest PDF page any block of ``document`` is on (1 when no
    block names a page)."""
    pages = [page for block in document.blocks
             for page in block_pages(block)]
    return min(pages) if pages else 1
