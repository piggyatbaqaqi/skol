"""
Read a hand-labelled YEDDA file into plain text and labelled spans
(E6-3b-1, Experiment 6 plan §8.11 items 1 and 2).

YEDDA marks a span as ``[@text#Label*]``.  :func:`read_yedda` removes
the markup and returns the plain text, each well-formed span as
character offsets into it, and every place the markup is not
well-formed as a :class:`Problem` for review.  It never guesses: a
region it cannot read yields a problem and no span.

An opener inside an open span means the open span's closer is missing
(hand-v2 has 17 such; none is intentional nesting): that span is a
``missing-close`` problem and the new span starts as usual.

Lines starting ``<<<<<<<`` through the next line starting ``>>>>>>>``
are a git merge conflict left in the file (one hand-v2 file has one):
a ``merge-conflict`` problem, wherever the spans fall.  A marker line
without its partner is one on its own; a lone ``=======`` line is
text.  Problems come in order of where they start.

A label outside the allowed set needs a data fix.  The reader collects
every one in the document, then raises :class:`UnknownLabelError`.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Collection, List, Optional, Tuple

# Problem kinds.
MISSING_CLOSE = 'missing-close'  # a span opens inside an open span
UNCLOSED = 'unclosed'        # a span never closes
STRAY_CLOSE = 'stray-close'  # a closer with no open span
UNLABELLED = 'unlabelled'    # non-blank text outside every span
MERGE_CONFLICT = 'merge-conflict'  # a git conflict left in the file

_CONFLICT = re.compile(r'^(<{7}|>{7})[^\n]*', re.MULTILINE)
_TOKEN = re.compile(r'\[@|#([A-Za-z][\w-]*)\*\]')


@dataclasses.dataclass(frozen=True)
class HandSpan:
    """``text[start:end]`` carries ``label``; end exclusive."""

    start: int
    end: int
    label: str


@dataclasses.dataclass(frozen=True)
class Problem:
    """Markup to review: ``kind`` and the plain-text range it covers."""

    kind: str
    start: int
    end: int
    detail: str = ''


@dataclasses.dataclass(frozen=True)
class HandFile:
    """One file read: plain text, spans in order, problems in order."""

    text: str
    spans: Tuple[HandSpan, ...]
    problems: Tuple[Problem, ...]


class UnknownLabelError(ValueError):
    """Labels outside the allowed set, all of them in the document.

    ``labels`` holds ``(line, label)`` pairs, ``line`` 1-based in the
    YEDDA source, in source order."""

    def __init__(self, labels: Tuple[Tuple[int, str], ...]) -> None:
        self.labels = labels
        super().__init__('unknown labels: ' + ', '.join(
            f'line {line}: {label}' for line, label in labels))


def read_yedda(source: str, labels: Collection[str]) -> HandFile:
    """Read YEDDA ``source``; ``labels`` are the labels allowed.
    Raises :class:`UnknownLabelError` after reading the whole source
    if any span carries another label."""
    allowed = frozenset(labels)
    parts: List[str] = []
    length = 0
    spans: List[HandSpan] = []
    problems: List[Problem] = []
    unknown: List[Tuple[int, str]] = []
    open_at: Optional[int] = None
    last = 0

    def trimmed(kind: str, start: int, piece: str) -> None:
        """A problem over ``piece``, which begins at plain-text offset
        ``start``, less the whitespace at either end; nothing if that
        leaves nothing.  Between two tokens there is one piece."""
        lead = len(piece) - len(piece.lstrip())
        end = start + len(piece.rstrip())
        if end > start + lead:
            problems.append(Problem(kind, start + lead, end))

    for match in _TOKEN.finditer(source):
        before = source[last:match.start()]
        outside_from = length
        parts.append(before)
        length += len(before)
        last = match.end()
        if open_at is None:
            trimmed(UNLABELLED, outside_from, before)
        if match.group(0) == '[@':
            if open_at is not None:
                trimmed(MISSING_CLOSE, open_at, before)
            open_at = length
            continue
        label = match.group(1)
        if open_at is None:
            problems.append(Problem(STRAY_CLOSE, length, length, label))
        elif label in allowed:
            spans.append(HandSpan(open_at, length, label))
        else:
            unknown.append(
                (source.count('\n', 0, match.start()) + 1, label))
        open_at = None
    tail = source[last:]
    parts.append(tail)
    if open_at is None:
        trimmed(UNLABELLED, length, tail)
    else:
        trimmed(UNCLOSED, open_at, tail)
    if unknown:
        raise UnknownLabelError(tuple(unknown))
    text = ''.join(parts)
    problems.extend(_conflicts(text))
    problems.sort(key=lambda problem: problem.start)
    return HandFile(text, tuple(spans), tuple(problems))


def _conflicts(text: str) -> List[Problem]:
    """Each ``<<<<<<<`` line through the next ``>>>>>>>`` line, and
    each marker line left without its partner."""
    found: List[Problem] = []
    opened: Optional[Tuple[int, int]] = None
    for match in _CONFLICT.finditer(text):
        end = match.start() + len(match.group().rstrip())
        if match.group(1).startswith('<'):
            if opened is not None:
                found.append(Problem(MERGE_CONFLICT, *opened))
            opened = (match.start(), end)
        elif opened is not None:
            found.append(Problem(MERGE_CONFLICT, opened[0], end))
            opened = None
        else:
            found.append(Problem(MERGE_CONFLICT, match.start(), end))
    if opened is not None:
        found.append(Problem(MERGE_CONFLICT, *opened))
    return found
