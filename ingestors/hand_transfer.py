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

A block the first pass left under MIN_ALIGNED gets a second pass
(operator, 2026-12-17): its characters, whitespace ignored, against the
hand text no other block has taken, anywhere in the document.  That
catches words the reader split (``Wyk 1* ,`` for ``Wyk1*,``) and
blocks the reader moved (running heads, a DOI before the volume line).
The second pass stands only when it reaches MIN_ALIGNED; otherwise the
first pass's word counts are reported.  Hand text is used once.

A table still under MIN_ALIGNED gets a third, order-free pass
(operator, 2026-12-17): hand text may read a table column by column
where the OCR reads it row by row.  Its cell words (a table's text is
HTML; tags are word breaks) match as a multiset against the free hand
words between its aligned neighbours, and the result stands only when
it reaches MIN_ALIGNED.  Prose keeps its order.

A span edge is not a word edge: a word that runs across one sends its
block to review as ``damaged`` (operator, 2026-12-17).  En and em
dashes match like hyphens.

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
import html
import re
from typing import (
    Collection, Dict, List, Mapping, Optional, Sequence, Tuple)

from ingestors.document_model import Block, BlockKind, Document
from ingestors.hand_labels import HandFile, HandSpan

LABEL_SHARE = 0.9
SECOND_SHARE = 0.1
MIN_ALIGNED = 0.8
# The second pass keeps only runs of at least this many characters, so
# stray letters do not count as alignment.
MIN_RUN = 4

PAGE_MARKER = re.compile(r'--- PDF Page \d+ Label \S+ ---')

_WORD = re.compile(r'\S+')
_TAG = re.compile(r'<[^>]*>')
_HYPHENS = re.compile('[-\u2010\u00ad\u2013\u2014]')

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
    block, split into page markers and other orphans; the hand file's
    plain text, which the spans' offsets index."""

    blocks: Tuple[BlockResult, ...]
    page_markers: Tuple[HandSpan, ...]
    orphans: Tuple[HandSpan, ...]
    hand_text: str = ''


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
               or _split(start, end, hand.spans)
               for start, end, _key in hand_words]

    block_words: List[Tuple[int, str]] = []
    sizes: List[int] = []
    keys_of: List[List[str]] = []
    for index, block in enumerate(document.blocks):
        words = _words(_block_text(block))
        sizes.append(len(words))
        keys_of.append([key for _s, _e, key in words])
        block_words.extend((index, key) for _s, _e, key in words)

    matched: Dict[int, List[int]] = collections.defaultdict(list)
    matcher = difflib.SequenceMatcher(
        None, [key for _s, _e, key in hand_words],
        [key for _i, key in block_words], autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            matched[block_words[b + k][0]].append(a + k)

    used = {w for ws in matched.values() for w in ws}
    results: List[BlockResult] = []
    for index, block in enumerate(document.blocks):
        mine = matched.get(index, [])
        result = _result(index, sizes[index], mine, owner, damaged,
                         hand.spans)
        if sizes[index] and result.aligned < MIN_ALIGNED:
            second = _second_pass(index, _block_text(block), hand.text,
                                  hand_words, used, mine, owner,
                                  damaged, hand.spans)
            if second is not None and second[0].aligned >= MIN_ALIGNED:
                result, taken = second
                used.difference_update(mine)
                used.update(taken)
                matched[index] = sorted(taken)
        if (block.kind is BlockKind.TABLE and sizes[index]
                and result.aligned < MIN_ALIGNED):
            mine = matched.get(index, [])
            bag = _table_pass(keys_of[index], hand_words, used, mine,
                              _region(index, matched, len(hand_words)))
            third = _result(index, sizes[index], bag, owner, damaged,
                            hand.spans)
            if third.aligned >= MIN_ALIGNED:
                result = third
                used.difference_update(mine)
                used.update(bag)
                matched[index] = sorted(bag)
        results.append(result)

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
    return Transfer(tuple(results), tuple(page_markers), tuple(orphans),
                    hand.text)


def _hand_words(hand: HandFile, markers: Sequence[Tuple[int, int]]
                ) -> List[Tuple[int, int, str]]:
    """The hand text's words, marker text left out.  Page markers are
    word edges; span edges are not (see :func:`_split`)."""
    cuts = {0, len(hand.text)}
    for start, end in markers:
        cuts.update((start, end))
    edges = sorted(cuts)
    words: List[Tuple[int, int, str]] = []
    for start, end in zip(edges, edges[1:]):
        if not _inside(start, markers):
            words.extend(_words(hand.text, start, end))
    return words


def _region(index: int, matched: Mapping[int, Sequence[int]],
            count: int) -> Tuple[int, int]:
    """The hand words between block ``index``'s nearest aligned
    neighbours, as ``(first, stop)``: after the last word the block
    before holds and before the first the block after holds."""
    before = [i for i, ws in matched.items() if i < index and ws]
    after = [i for i, ws in matched.items() if i > index and ws]
    first = max(matched[max(before)]) + 1 if before else 0
    stop = min(matched[min(after)]) if after else count
    return first, stop


def _table_pass(keys: Sequence[str],
                hand_words: Sequence[Tuple[int, int, str]],
                used: Collection[int], mine: Sequence[int],
                region: Tuple[int, int]) -> List[int]:
    """A table's words matched as a multiset, ignoring order, against
    the free hand words (no other block's, plus its own) in
    ``region``: each key takes the earliest such word not yet taken."""
    own = set(mine)
    free: Dict[str, List[int]] = collections.defaultdict(list)
    for number in range(*region):
        if number in used and number not in own:
            continue
        free[hand_words[number][2]].append(number)
    taken: List[int] = []
    for key in keys:
        if free.get(key):
            taken.append(free[key].pop(0))
    return taken


def _block_text(block: Block) -> str:
    """The block's words as text.  A table's text is HTML (the JATS
    and olmOCR readers): its words are its cells', so each tag is a
    word break and entities are read."""
    if block.kind is not BlockKind.TABLE:
        return block.text
    return html.unescape(_TAG.sub(' ', block.text))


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


def _split(start: int, end: int, spans: Sequence[HandSpan]) -> bool:
    """Whether a span edge falls strictly inside ``[start, end)``."""
    return any(start < edge < end
               for span in spans for edge in (span.start, span.end))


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


def _letters(text: str) -> str:
    """``text`` without whitespace or hyphens and dashes."""
    return _HYPHENS.sub('', ''.join(text.split()))


def _second_pass(index: int, block_text: str, hand_text: str,
                 hand_words: Sequence[Tuple[int, int, str]],
                 used: Collection[int], mine: Sequence[int],
                 owner: Sequence[Optional[int]],
                 damaged: Sequence[bool], spans: Sequence[HandSpan]
                 ) -> Optional[Tuple[BlockResult, List[int]]]:
    """Align the block's letters with the free hand text (words no
    other block holds, plus this block's own), in hand order.  The
    result counts letters, and the hand words whose letters it used."""
    target = _letters(block_text)
    if not target:
        return None
    own = set(mine)
    pool: List[str] = []
    word_of: List[int] = []
    for number, (start, end, _key) in enumerate(hand_words):
        if number in used and number not in own:
            continue
        letters = _letters(hand_text[start:end])
        pool.append(letters)
        word_of.extend([number] * len(letters))
    matcher = difflib.SequenceMatcher(None, target, ''.join(pool),
                                      autojunk=False)
    taken: List[int] = []
    for _a, b, size in matcher.get_matching_blocks():
        if size >= MIN_RUN:
            taken.extend(word_of[b:b + size])
    result = _result(index, len(target), taken, owner, damaged, spans)
    return result, sorted(set(taken))


def _result(index: int, size: int, matched: Sequence[int],
            owner: Sequence[Optional[int]], damaged: Sequence[bool],
            spans: Sequence[HandSpan]) -> BlockResult:
    """``matched`` holds the hand word behind each matched unit (word,
    or letter in the second pass) of a block of ``size`` units."""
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
