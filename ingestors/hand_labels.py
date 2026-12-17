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

A label outside the allowed set needs a data fix.  The reader collects
every one in the document, then raises :class:`UnknownLabelError`.
"""
from __future__ import annotations

import dataclasses
from typing import Collection, Tuple

# Problem kinds.
MISSING_CLOSE = 'missing-close'  # a span opens inside an open span
UNCLOSED = 'unclosed'        # a span never closes
STRAY_CLOSE = 'stray-close'  # a closer with no open span
UNLABELLED = 'unlabelled'    # non-blank text outside every span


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
    raise NotImplementedError
