"""
Rules that retag spans of the hand-v2 YEDDA files by their text.

Each rule is one row of ``RULES``: a name, what the rule is for, the
test on a span's text, the label it gives, and, optionally, the only
labels it may replace.  To add a rule, add a row; to add a citation
word, add a string to ``ILLUSTRATION_CITATION_OPENINGS``.  The words of
the legend headings are tables in ``ingestors/caption_text.py``.

``bin/retag_hand_spans.py`` runs the rules over the hand files.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, List, Sequence, Tuple

from ingestors.caption_text import is_legend_heading

# How an illustration citation opens, matched exactly except that a
# space matches any whitespace.  "Illustration(s)" needs its colon:
# "Illustrations of the type are lacking." is prose.
ILLUSTRATION_CITATION_OPENINGS: Tuple[str, ...] = (
    'Icon.',
    'Illustration:',
    'Illustrations:',
    'ILLUSTRATIONS:',
    'Selected icons.',
    'Selected icons:',
    'Selected icons,',
)


def is_illustration_citation(text: str) -> bool:
    """Whether a span's text opens with an illustration citation."""
    raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class RetagRule:
    """Spans whose text passes ``matches`` get the label ``target``.

    ``sources``, if not empty, are the only labels the rule replaces.
    """

    name: str
    description: str
    matches: Callable[[str], bool]
    target: str
    sources: Tuple[str, ...] = ()


# In order: the first rule that applies to a span decides its label.
RULES: Tuple[RetagRule, ...] = (
    RetagRule(
        name='illustration-citations',
        description='a citation of published illustrations is part of '
                    'the taxonomic act',
        matches=is_illustration_citation,
        target='Nomenclature'),
    RetagRule(
        name='legend-headings',
        description='a heading over figure legends is caption text',
        matches=is_legend_heading,
        target='Figure-caption'),
)


@dataclasses.dataclass(frozen=True)
class Retag:
    """A retagged span: the line its ``[@`` is on (counting from 1),
    the rule's name, the old and new labels, and the text."""

    line: int
    rule: str
    old: str
    new: str
    text: str


def retag_spans(ann: str, rules: Sequence[RetagRule] = RULES
                ) -> Tuple[str, List[Retag]]:
    """``ann``, a YEDDA file, with ``rules`` applied, and the spans
    retagged.  Only labels change.

    A rule applies to a span whose text it matches and whose label is
    one of its sources or already its target.  The first that applies
    decides, so a later rule never retags what an earlier one settled.
    """
    raise NotImplementedError
