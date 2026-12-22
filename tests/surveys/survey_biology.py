"""Survey the hand files' ``Biology`` spans for a hand pass (Trello E6-3a).

Read-only.  Writes a review TSV with three groups:

* ``A`` -- ``Biology`` spans that hold another section's material, by
  the cues in :data:`OTHER_SECTION_CUES`;
* ``B`` -- spans under other labels that open like Biology, by
  :data:`BIOLOGY_OPENINGS`;
* ``C`` -- a seeded random sample of ``Biology`` spans that match no
  cue, to estimate what the cues miss (docs/plans/e6-eval-split.md §8.1).

The cue tables are data: add a row to extend them.

A survey is checked by the person who reviews its output, so it has no
``_test.py`` (CLAUDE.md).  First run 2026-12-22: 311 rows (A 146, B 65,
C 100).

Usage::

    python tests/surveys/survey_biology.py [--hand-dir DIR] [--sample N]
        [--seed S] [--per-doc K] OUT.tsv
"""
import argparse
import csv
import random
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Pattern, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ingestors.yedda_tags import parse_yedda_blocks  # noqa: E402

HAND_DIR = Path.home() / 'lab/skol/skol_ann_merged_processed'
BIOLOGY = 'Biology'

# (suggested label, cue name, pattern).  A Biology span matching one of
# these may hold that section's material.  Patterns are case-sensitive;
# those that want otherwise start with ``(?i)``.
OTHER_SECTION_CUES: Tuple[Tuple[str, str, str], ...] = (
    ('Type-designation', 'type-word',
     r'(?i)\b(holo|iso|lecto|neo|epi|para|syn)typ\w*'),
    ('Type-designation', 'typus', r'(?i)\btypus\b|\btype\s*:'),
    ('Materials-examined', 'examined',
     r'(?i)\b(specimens?|materials?|collections?)\s+(examined|studied|seen)'),
    ('Materials-examined', 'collector', r'(?i)\b(leg|coll|det)\.\s'),
    # An herbarium or collection acronym and a number that isn't a year;
    # Roman-numeral months (IX 1994) excluded.
    ('Materials-examined', 'herbarium-number',
     r'\b(?![IVX]+\b)[A-Z]{2,6}\s?(?!(?:1[5-9]|20)\d\d\b)\d{3,}\b'),
    ('Description', 'measurement', r'\d\s*(?:µm|μm|um)\b'),
    ('Notes', 'notes-head',
     r'(?i)(?:^|[.;]\s+)(?:notes?|remarks?|comments?|discussion)\s*[:.—-]'),
)

# (cue name, pattern) matched at the start of a non-Biology span.
BIOLOGY_OPENINGS: Tuple[Tuple[str, str], ...] = (
    ('habitat', r'hab(?:itat|\.)'),
    ('ecology', r'ecolog\w*'),
    ('distribution', r'distribution|geographic\w* distribution'),
    ('substrate', r'substrat\w*'),
    ('host', r'(?:known\s+)?hosts?\b'),
    ('known-from', r'known\s+(?:from|only|distribution)'),
    ('phenology', r'phenolog\w*|season\b|fruiting\b'),
)

_OTHER: List[Tuple[str, str, Pattern[str]]] = [
    (label, name, re.compile(p)) for label, name, p in OTHER_SECTION_CUES]
_OPEN: List[Tuple[str, Pattern[str]]] = [
    (name, re.compile(r'^\W*(?:' + p + r')', re.I))
    for name, p in BIOLOGY_OPENINGS]

FIELDS = ('group', 'cue', 'label', 'suggested_label', 'training_id',
          'span_line', 'text')


def spans(hand_dir: Path) -> Iterator[Tuple[str, int, str, str]]:
    """Every span as ``(training_id, line, label, text)``."""
    for path in sorted(hand_dir.glob('*/article.txt.ann')):
        ann = path.read_text(encoding='utf-8')
        for block in parse_yedda_blocks(ann):
            line = ann.count('\n', 0, ann.rfind('[@', 0, block.start)) + 1
            yield path.parent.name, line, block.label, block.text


def other_section_cues(text: str) -> List[Tuple[str, str]]:
    """``(suggested label, cue name)`` for each cue ``text`` matches."""
    return [(label, name) for label, name, rx in _OTHER if rx.search(text)]


def biology_opening(text: str) -> str:
    """The name of the Biology opening ``text`` starts with, or ''."""
    for name, rx in _OPEN:
        if rx.match(text):
            return name
    return ''


def flat(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def survey(rows: Sequence[Tuple[str, int, str, str]], sample: int,
           seed: int, per_doc: int) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    clean: List[Tuple[str, int, str, str]] = []
    for tid, line, label, text in rows:
        if label == BIOLOGY:
            cues = other_section_cues(text)
            if cues:
                out.append(dict(
                    group='A', cue=','.join(n for _, n in cues), label=label,
                    suggested_label=','.join(sorted({lab for lab, _ in cues})),
                    training_id=tid, span_line=line, text=flat(text)))
            else:
                clean.append((tid, line, label, text))
        else:
            name = biology_opening(text)
            if name:
                out.append(dict(group='B', cue=name, label=label,
                                suggested_label=BIOLOGY, training_id=tid,
                                span_line=line, text=flat(text)))
    rng = random.Random(seed)
    rng.shuffle(clean)
    taken: Dict[str, int] = {}
    for tid, line, label, text in clean:
        if len([r for r in out if r['group'] == 'C']) >= sample:
            break
        if taken.get(tid, 0) >= per_doc:
            continue
        taken[tid] = taken.get(tid, 0) + 1
        out.append(dict(group='C', cue='random', label=label,
                        suggested_label='', training_id=tid, span_line=line,
                        text=flat(text)))
    out.sort(key=lambda r: (r['group'], r['training_id'], r['span_line']))
    return out


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--hand-dir', type=Path, default=HAND_DIR)
    parser.add_argument('--sample', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261222)
    parser.add_argument('--per-doc', type=int, default=3)
    args = parser.parse_args(argv)
    rows = list(spans(args.hand_dir))
    if not rows:
        parser.error(f'no hand files under {args.hand_dir}')
    result = survey(rows, args.sample, args.seed, args.per_doc)
    with args.out.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter='\t')
        writer.writeheader()
        writer.writerows(result)
    counts: Dict[str, int] = {}
    for r in result:
        counts[str(r['group'])] = counts.get(str(r['group']), 0) + 1
    print(counts, file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
