"""
Agreement between the OCR engines' own block roles and the hand
layout labels (E6-2's "measure first", Trello m3Cju1oG).

Docling names a block's role in its item label (``page_header``,
``caption``, ``table``, ...); the reader keeps it as the block kind or,
for roles the kind can't say, as a ``layout`` assertion from origin
``ocr-layout``.  olmOCR gives only block kinds, and leaves page headers
out of its text.  This module maps those roles onto the label set's
layout tags and counts, per tag, how often the engine and the hand set
agree, so E6-2 can be sized: a filter only has to do what the engines
don't already do.

The comparison doesn't care where the predicted roles come from, so
another role source (a GROBID spike, E6-6s) needs only its own role
table.
"""
from __future__ import annotations

import collections
import dataclasses
from typing import (
    Any, Counter, Dict, Iterable, List, Mapping, Optional, Sequence,
    Tuple)

from ingestors.document_model import Block, Document

# The reader's origin for layout assertions (docling_reader.LAYOUT_ORIGIN).
OCR_LAYOUT_ORIGIN = 'ocr-layout'

# Engine role -> hand-v2 layout tag.  Roles not listed predict no
# layout tag.
ROLE_TAGS: Dict[str, str] = {
    'page_header': 'Page-header',
    'page_footer': 'Page-header',
    'caption': 'Figure-caption',
    'table': 'Table',
    'reference': 'Bibliography',
    'document_index': 'ToC-entry',
    'key_couplet': 'Key',
}


def engine_role(block: Block) -> str:
    """The engine's role for ``block``: its ``ocr-layout`` assertion's
    value when it has one, otherwise its kind."""
    raise NotImplementedError


def predicted_tag(block: Block,
                  role_tags: Mapping[str, str] = ROLE_TAGS
                  ) -> Optional[str]:
    """The layout tag the engine's role implies, or None."""
    raise NotImplementedError


@dataclasses.dataclass
class Comparison:
    """One document's comparison.

    ``pairs`` counts (hand tag, predicted tag or None) over blocks with
    one hand label; ``roles`` counts (hand tag, raw engine role) over
    the same blocks; ``dropped`` counts hand spans no block took, by
    tag; ``mixed`` counts review blocks whose label shares include a
    tag.  A document whose labels don't match its blocks is ``stale``
    and counts nothing.
    """

    pairs: Counter[Tuple[str, Optional[str]]] = dataclasses.field(
        default_factory=collections.Counter)
    roles: Counter[Tuple[str, str]] = dataclasses.field(
        default_factory=collections.Counter)
    dropped: Counter[str] = dataclasses.field(
        default_factory=collections.Counter)
    mixed: Counter[str] = dataclasses.field(
        default_factory=collections.Counter)
    disagreements: List[Dict[str, Any]] = dataclasses.field(
        default_factory=list)
    stale: bool = False


def compare(document: Document, labels: Iterable[Mapping[str, Any]],
            review: Optional[Mapping[str, Any]], tags: Iterable[str],
            roles: Optional[Sequence[str]] = None,
            role_tags: Mapping[str, str] = ROLE_TAGS) -> Comparison:
    """Compare one document's hand labels (the label store's ``labels``
    entries from every layer) and review record with predicted roles.

    ``roles`` holds one predicted role per block; by default each
    block's engine role.  ``tags`` are the layout tags being measured;
    a disagreement is a block where the hand tag or the predicted tag
    is one of them and the two differ.

    Raises:
        ValueError: when ``roles`` doesn't have one role per block.
    """
    raise NotImplementedError


def merge(comparisons: Iterable[Comparison]) -> Comparison:
    """The sum of several comparisons; stale ones are skipped."""
    raise NotImplementedError


def scores(comparison: Comparison, tags: Iterable[str],
           role_tags: Mapping[str, str] = ROLE_TAGS
           ) -> Dict[str, Dict[str, Any]]:
    """Per tag: ``hand`` (blocks the hand set gives the tag),
    ``predicted`` (blocks the engine gives it), ``agreed``,
    ``precision`` and ``recall`` (None when undefined), ``dropped`` and
    ``mixed``, and ``missed_as``: the engine roles of the hand tag's
    blocks it didn't predict, as [role, count], most common first and
    ties by name."""
    raise NotImplementedError
