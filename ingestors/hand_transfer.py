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

import bisect
import collections
import dataclasses
import difflib
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ingestors.document_model import Document
from ingestors.hand_labels import HandFile, HandSpan

LABEL_SHARE = 0.9
SECOND_SHARE = 0.1
MIN_ALIGNED = 0.8

PAGE_MARKER = re.compile(r'--- PDF Page \d+ Label \S+ ---')

_WORD = re.compile(r'\S+')
_HYPHENS = re.compile('[-\u2010\u00ad]')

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
    markers = [(m.start(), m.end())
               for m in PAGE_MARKER.finditer(hand.text)]
    hand_words = _hand_words(hand, markers)
    span_starts = [span.start for span in hand.spans]
    problems = sorted((p.start, p.end) for p in hand.problems)
    owner: List[Optional[int]] = [
        _containing(span_starts, hand.spans, start)
        for start, _end, _key in hand_words]
    damaged = [_overlaps(start, end, problems)
               for start, end, _key in hand_words]

    block_words: List[Tuple[int, str]] = []
    sizes: List[int] = []
    for index, block in enumerate(document.blocks):
        words = _words(block.text)
        sizes.append(len(words))
        block_words.extend((index, key) for _s, _e, key in words)

    matched: Dict[int, List[int]] = collections.defaultdict(list)
    matcher = difflib.SequenceMatcher(
        None, [key for _s, _e, key in hand_words],
        [key for _i, key in block_words], autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            matched[block_words[b + k][0]].append(a + k)

    results = tuple(
        _result(index, sizes[index], matched.get(index, []), owner,
                damaged, hand.spans)
        for index in range(len(document.blocks)))

    placed = {owner[w] for ws in matched.values() for w in ws}
    has_words = {o for o in owner}
    page_markers: List[HandSpan] = []
    orphans: List[HandSpan] = []
    for number, span in enumerate(hand.spans):
        if number in placed:
            continue
        if number in has_words:
            orphans.append(span)
        elif any(span.start <= start and end <= span.end
                 for start, end in markers):
            page_markers.append(span)
    return Transfer(results, tuple(page_markers), tuple(orphans))


def _hand_words(hand: HandFile, markers: Sequence[Tuple[int, int]]
                ) -> List[Tuple[int, int, str]]:
    """The hand text's words.  Span edges and page markers are word
    edges: spans that touch in the markup are not one word.  Marker
    text is left out."""
    cuts = {0, len(hand.text)}
    for span in hand.spans:
        cuts.update((span.start, span.end))
    for start, end in markers:
        cuts.update((start, end))
    edges = sorted(cuts)
    words: List[Tuple[int, int, str]] = []
    for start, end in zip(edges, edges[1:]):
        if not _inside(start, markers):
            words.extend(_words(hand.text, start, end))
    return words


def _words(text: str, begin: int = 0, stop: Optional[int] = None
           ) -> List[Tuple[int, int, str]]:
    """``(start, end, key)`` per word of ``text[begin:stop]``, offsets
    into ``text``.  A word ending in a hyphen at a line end is joined
    with the next; keys drop hyphens, so either form of a hyphenated
    word matches the joined one."""
    stop = len(text) if stop is None else stop
    words: List[Tuple[int, int, str]] = []
    pending: Optional[Tuple[int, int, str]] = None
    for match in _WORD.finditer(text, begin, stop):
        start, end, word = match.start(), match.end(), match.group()
        if pending is not None:
            start, word = pending[0], pending[2] + word
            pending = None
        if (len(word) > 1 and word.endswith('-')
                and '\n' in text[end:_next_word(text, end, stop)]):
            pending = (start, end, word)
            continue
        words.append((start, end, _HYPHENS.sub('', word) or word))
    if pending is not None:
        start, end, word = pending
        words.append((start, end, _HYPHENS.sub('', word) or word))
    return words


def _next_word(text: str, end: int, stop: int) -> int:
    match = _WORD.search(text, end, stop)
    return match.start() if match else stop


def _inside(position: int, ranges: Sequence[Tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in ranges)


def _containing(starts: Sequence[int], spans: Sequence[HandSpan],
                position: int) -> Optional[int]:
    """The number of the span holding ``position``, if any."""
    number = bisect.bisect_right(starts, position) - 1
    if number >= 0 and position < spans[number].end:
        return number
    return None


def _overlaps(start: int, end: int,
              ranges: Sequence[Tuple[int, int]]) -> bool:
    return any(a < end and start < b for a, b in ranges)


def _result(index: int, size: int, matched: Sequence[int],
            owner: Sequence[Optional[int]], damaged: Sequence[bool],
            spans: Sequence[HandSpan]) -> BlockResult:
    if size == 0:
        return BlockResult(index, NO_TEXT, None, (), 0.0)
    aligned = len(matched) / size
    counts = collections.Counter(
        spans[o].label for o in (owner[w] for w in matched)
        if o is not None)
    total = len(matched)
    shares = tuple(sorted(
        ((label, n / total) for label, n in counts.items()),
        key=lambda pair: (-pair[1], pair[0])))
    if any(damaged[w] for w in matched):
        outcome = DAMAGED
    elif aligned < MIN_ALIGNED:
        outcome = UNALIGNED
    elif (shares and shares[0][1] >= LABEL_SHARE
          and (len(shares) == 1 or shares[1][1] < SECOND_SHARE)):
        return BlockResult(index, LABELLED, shares[0][0], shares, aligned)
    else:
        outcome = TWO_LABELS
    return BlockResult(index, outcome, None, shares, aligned)
