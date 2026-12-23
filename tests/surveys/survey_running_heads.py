"""Survey the hand files for journal running heads not labelled ``Page-header``.

Read-only.  Writes a review TSV of short spans that look like a journal's
running head (by :data:`RUNNING_HEAD_CUES`) but carry another label.
Some are correct: the journal's name on an article's first page is front
matter, not a running head, so ``block`` (the span's position in its
document, from 1) is given to help tell them apart.

The cue table is data: add a row to extend it.

A survey is checked by the person who reviews its output, so it has no
``_test.py`` (CLAUDE.md).  First run 2026-12-23: 29 rows in 12 documents.

Usage::

    python tests/surveys/survey_running_heads.py [--hand-dir DIR]
        [--max-len N] OUT.tsv
"""
import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Iterator, List, Pattern, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ingestors.yedda_tags import parse_yedda_blocks  # noqa: E402

HAND_DIR = Path.home() / 'lab/skol/skol_ann_merged_processed'
PAGE_HEADER = 'Page-header'
# Running heads are short; longer spans that mention the journal are
# usually citations or front matter.
MAX_LEN = 90

# (cue name, pattern).  Patterns are case-sensitive; those that want
# otherwise start with ``(?i)``.
RUNNING_HEAD_CUES: Tuple[Tuple[str, str], ...] = (
    ('persoonia', r'(?i)^\s*(\d+\s+)?PERSOONIA\s*[—–-]*\s*Vol\.?\s*\d+'),
    ('mycotaxon-page', r'(?i)^\s*\d+\s+MYCOTAXON\b'),
    ('mycotaxon-volume', r'(?i)^\s*VOLUME\s+\d+.*MYCOTAXON'),
)

COLUMNS = ('cue', 'label', 'training_id', 'span_line', 'block', 'text')


def compile_cues(cues: Sequence[Tuple[str, str]]
                 ) -> List[Tuple[str, Pattern[str]]]:
    """Compile a cue table."""
    return [(name, re.compile(pattern)) for name, pattern in cues]


def survey(hand_dir: Path, max_len: int) -> Iterator[Tuple[str, ...]]:
    """Yield one row per short non-Page-header span matching a cue."""
    cues = compile_cues(RUNNING_HEAD_CUES)
    for path in sorted(hand_dir.glob('*/article.txt.ann')):
        ann = path.read_text()
        for number, block in enumerate(parse_yedda_blocks(ann), start=1):
            if block.label == PAGE_HEADER or len(block.text) >= max_len:
                continue
            hits = [name for name, pattern in cues
                    if pattern.search(block.text)]
            if not hits:
                continue
            line = ann.count('\n', 0, ann.rfind('[@', 0, block.start)) + 1
            yield (','.join(hits), block.label, path.parent.name,
                   str(line), str(number),
                   ' '.join(block.text.split()))


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('out', type=Path, help='review TSV to write')
    parser.add_argument('--hand-dir', type=Path, default=HAND_DIR)
    parser.add_argument('--max-len', type=int, default=MAX_LEN)
    args = parser.parse_args(argv)
    rows = list(survey(args.hand_dir, args.max_len))
    with args.out.open('w', newline='') as out:
        writer = csv.writer(out, delimiter='\t', lineterminator='\n')
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    docs = len({row[2] for row in rows})
    print(f'{len(rows)} rows in {docs} documents -> {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
