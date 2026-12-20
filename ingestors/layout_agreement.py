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
from ingestors.label_store import text_digest

# The reader's origin for layout assertions (docling_reader.LAYOUT_ORIGIN).
OCR_LAYOUT_ORIGIN = 'ocr-layout'

# Engine role -> hand-v2 layout tag, for any engine.  Roles not listed
# predict no layout tag.  Docling's document_index is left out: 21 of
# its 28 such blocks in hand-v2 are keys (E6-2d decides).  The report
# uses each engine's own table (ingestors/layout_roles.py).
ROLE_TAGS: Dict[str, str] = {
    'page_header': 'Page-header',
    'page_footer': 'Page-header',
    'caption': 'Figure-caption',
    'table': 'Table',
    'reference': 'Bibliography',
    'key_couplet': 'Key',
}

# Characters of block text a disagreement quotes.
TEXT_LIMIT = 200


def engine_role(block: Block) -> str:
    """The engine's role for ``block``: its ``ocr-layout`` assertion's
    value when it has one, otherwise its kind."""
    for assertion in block.assertions:
        if (assertion.layer == 'layout'
                and assertion.origin == OCR_LAYOUT_ORIGIN):
            return assertion.value
    return block.kind.value


def predicted_tag(block: Block,
                  role_tags: Mapping[str, str] = ROLE_TAGS
                  ) -> Optional[str]:
    """The layout tag the engine's role implies, or None."""
    return role_tags.get(engine_role(block))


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
    if roles is None:
        roles = [engine_role(block) for block in document.blocks]
    if len(roles) != len(document.blocks):
        raise ValueError(f'{len(roles)} roles for '
                         f'{len(document.blocks)} blocks')
    measured = set(tags)
    entries = sorted(labels, key=lambda entry: entry['block'])
    for entry in entries:
        index = entry['block']
        if (not 0 <= index < len(document.blocks)
                or entry.get('text_digest')
                != text_digest(document.blocks[index].text)):
            return Comparison(stale=True)
    result = Comparison()
    for entry in entries:
        index, hand = entry['block'], entry['label']
        role = roles[index]
        predicted = role_tags.get(role)
        result.pairs[(hand, predicted)] += 1
        result.roles[(hand, role)] += 1
        if hand != predicted and (hand in measured
                                  or predicted in measured):
            result.disagreements.append({
                'block': index, 'hand': hand, 'role': role,
                'predicted': predicted,
                'text': document.blocks[index].text[:TEXT_LIMIT]})
    if review is not None:
        for block in review.get('blocks') or []:
            for label, _share in block.get('shares') or []:
                result.mixed[label] += 1
        for orphan in review.get('orphans') or []:
            result.dropped[orphan['label']] += 1
    return result


def merge(comparisons: Iterable[Comparison]) -> Comparison:
    """The sum of several comparisons; stale ones are skipped."""
    total = Comparison()
    for comparison in comparisons:
        if comparison.stale:
            continue
        total.pairs.update(comparison.pairs)
        total.roles.update(comparison.roles)
        total.dropped.update(comparison.dropped)
        total.mixed.update(comparison.mixed)
        total.disagreements.extend(comparison.disagreements)
    return total


def scores(comparison: Comparison, tags: Iterable[str],
           role_tags: Mapping[str, str] = ROLE_TAGS
           ) -> Dict[str, Dict[str, Any]]:
    """Per tag: ``hand`` (blocks the hand set gives the tag),
    ``predicted`` (blocks the engine gives it), ``agreed``,
    ``precision`` and ``recall`` (None when undefined), ``dropped`` and
    ``mixed``, and ``missed_as``: the engine roles of the hand tag's
    blocks it didn't predict, as [role, count], most common first and
    ties by name."""
    result: Dict[str, Dict[str, Any]] = {}
    for tag in tags:
        hand = sum(n for (h, _p), n in comparison.pairs.items()
                   if h == tag)
        predicted = sum(n for (_h, p), n in comparison.pairs.items()
                        if p == tag)
        agreed = comparison.pairs.get((tag, tag), 0)
        missed: Counter[str] = collections.Counter()
        for (h, role), n in comparison.roles.items():
            if h == tag and role_tags.get(role) != tag:
                missed[role] += n
        result[tag] = {
            'hand': hand,
            'predicted': predicted,
            'agreed': agreed,
            'precision': agreed / predicted if predicted else None,
            'recall': agreed / hand if hand else None,
            'dropped': comparison.dropped.get(tag, 0),
            'mixed': comparison.mixed.get(tag, 0),
            'missed_as': [[role, n] for role, n in sorted(
                missed.items(), key=lambda item: (-item[1], item[0]))],
        }
    return result
