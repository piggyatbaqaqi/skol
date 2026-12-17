"""
Carry hand labels onto the document model's blocks by word alignment
(E6-3b-2, Experiment 6 plan §8.11 item 1).

:func:`transfer` aligns the words of a hand file's plain text
(:func:`ingestors.hand_labels.read_yedda`) with the words of a
document's blocks, ignoring whitespace.  A word hyphenated at a line
end matches both the joined word and the word with its hyphen: which
is right is the reader's business, and alignment does not guess
(operator, 2026-12-17).  Each
block's matched words point back to hand spans, which decide its
outcome (operator, 2026-12-17):

* ``labelled``: at least LABEL_SHARE of its matched words carry one
  label, and no other label reaches SECOND_SHARE;
* ``two-labels``: a second label reaches SECOND_SHARE (review; usually
  a run-in head);
* ``unaligned``: under MIN_ALIGNED of its words matched (review);
* ``damaged``: a matched word falls in one of the reader's problems
  (review);
* ``no-text``: the block has no words.

Hand spans no block took are reported, never dropped.  Spans made only
of the page markers the old extraction wrote
(``--- PDF Page N Label N ---``) are expected to land nowhere and are
reported apart from other orphans, so an alignment bug cannot hide
among them.  Marker text is left out of the alignment.

The function is pure: writing the results is E6-3b-3's job.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Tuple

from ingestors.document_model import Document
from ingestors.hand_labels import HandFile, HandSpan

LABEL_SHARE = 0.9
SECOND_SHARE = 0.1
MIN_ALIGNED = 0.8

PAGE_MARKER = re.compile(r'--- PDF Page \d+ Label \S+ ---')

# Block outcomes.
LABELLED = 'labelled'
TWO_LABELS = 'two-labels'
UNALIGNED = 'unaligned'
DAMAGED = 'damaged'
NO_TEXT = 'no-text'


@dataclasses.dataclass(frozen=True)
class BlockResult:
    """One block's outcome.  ``label`` is set only when ``labelled``.
    ``shares`` gives each label's share of the matched words, largest
    first; ``aligned`` the share of the block's words that matched."""

    index: int
    outcome: str
    label: str | None
    shares: Tuple[Tuple[str, float], ...]
    aligned: float


@dataclasses.dataclass(frozen=True)
class Transfer:
    """Every block's result in order; hand spans that reached no
    block, split into page markers and other orphans."""

    blocks: Tuple[BlockResult, ...]
    page_markers: Tuple[HandSpan, ...]
    orphans: Tuple[HandSpan, ...]


def transfer(hand: HandFile, document: Document) -> Transfer:
    """Align ``hand`` with ``document``'s blocks; see the module."""
    raise NotImplementedError
