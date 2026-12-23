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
import re
from typing import Callable, Collection, List, Optional, Sequence, Tuple

from ingestors.caption_text import is_legend_heading
from ingestors.yedda_tags import YeddaBlock, parse_yedda_blocks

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

_CITATION = re.compile(r'\s*(?:' + '|'.join(
    re.escape(opening).replace(r'\ ', r'\s+')
    for opening in ILLUSTRATION_CITATION_OPENINGS) + ')')


def is_illustration_citation(text: str) -> bool:
    """Whether a span's text opens with an illustration citation."""
    return _CITATION.match(text) is not None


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

    def applies(self, block: YeddaBlock) -> bool:
        """Whether the rule decides ``block``'s label.  It still does
        once the block has the target label, so a second pass agrees
        with the first."""
        return ((not self.sources or block.label == self.target
                 or block.label in self.sources)
                and self.matches(block.text))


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


def unknown_labels(rules: Sequence[RetagRule], tags: Collection[str]
                   ) -> List[str]:
    """Every label ``rules`` name, as target or source, that isn't in
    ``tags``, as ``<rule>: <label>``, in table order."""
    return [f'{rule.name}: {label}' for rule in rules
            for label in (rule.target, *rule.sources)
            if label not in tags]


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
    pieces: List[str] = []
    retags: List[Retag] = []
    done = 0
    for block in parse_yedda_blocks(ann):
        rule: Optional[RetagRule] = next(
            (rule for rule in rules if rule.applies(block)), None)
        if rule is None or rule.target == block.label:
            continue
        # The label follows the "#" that closes the block's text.
        label_start = ann.index('#', block.end) + 1
        opening = ann.rfind('[@', 0, block.start)
        retags.append(Retag(line=ann.count('\n', 0, opening) + 1,
                            rule=rule.name, old=block.label,
                            new=rule.target, text=block.text))
        pieces += [ann[done:label_start], rule.target]
        done = label_start + len(block.label)
    pieces.append(ann[done:])
    return ''.join(pieces), retags
