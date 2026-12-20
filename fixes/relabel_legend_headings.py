#!/usr/bin/env python3
"""
One-time fix: tag the hand files' figure-legend headings Figure-caption.

A section of figure legends often opens with a heading ("EXPLANATION
OF FIGURES", "FIGURE LEGENDS", "Legends to Figures 1-25, 41-48").  The
operator ruled (2026-12-20) that such a heading is a caption: it is
about illustrations, and that it is a heading is a matter of position,
which the structure layer and the segmenter (E6-6) record.  The 190
hand files tagged 6 of them Figure-caption and 23 Misc-exposition.

This retags every span that ``ingestors.caption_text.is_legend_heading``
accepts and isn't Figure-caption yet, in every hand file
(``--hand-dir``, else ``HAND_DIR``, else
~/lab/skol/skol_ann_merged_processed).  Only the label changes; the
rest of each file is unchanged, byte for byte.  A dry run unless
``--write``; ``--review PATH`` writes the retagged spans as a TSV
(training id, line, old label, text).  A second run finds nothing to
do.

Prints a JSON report: files read, files changed, spans retagged, the
old labels counted, and whether the files were written.
"""

from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

from env_config import common_parser  # noqa: E402
from import_hand_labels import (  # noqa: E402
    DEFAULT_HAND_DIR,
    HAND_FILE,
    hand_dir,
)
from ingestors.caption_text import is_legend_heading  # noqa: E402
from ingestors.yedda_tags import parse_yedda_blocks  # noqa: E402

# The tag a legend heading gets.
FIGURE_CAPTION = 'Figure-caption'

REVIEW_HEADER = ('training_id', 'line', 'old_label', 'text')


@dataclasses.dataclass(frozen=True)
class Retag:
    """A span the fix retagged: the line its ``[@`` is on (counting
    from 1), its old label, and its text."""

    line: int
    old: str
    text: str


def retag_legend_headings(ann: str) -> Tuple[str, List[Retag]]:
    """``ann``, a YEDDA file, with every figure-legend heading tagged
    Figure-caption, and the spans retagged."""
    pieces: List[str] = []
    retags: List[Retag] = []
    done = 0
    for block in parse_yedda_blocks(ann):
        if block.label == FIGURE_CAPTION or not is_legend_heading(
                block.text):
            continue
        # The label follows the "#" that closes the block's text.
        label_start = ann.index('#', block.end) + 1
        opening = ann.rfind('[@', 0, block.start)
        retags.append(Retag(line=ann.count('\n', 0, opening) + 1,
                            old=block.label, text=block.text))
        pieces += [ann[done:label_start], FIGURE_CAPTION]
        done = label_start + len(block.label)
    pieces.append(ann[done:])
    return ''.join(pieces), retags


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Tag the hand files\' figure-legend headings '
                    'Figure-caption.  A dry run unless --write.')
    parser.add_argument('--hand-dir', type=Path, default=None,
                        help='the hand files (default: HAND_DIR, else '
                             f'{DEFAULT_HAND_DIR})')
    parser.add_argument('--write', action='store_true',
                        help='rewrite the files (default: report only)')
    parser.add_argument('--review', type=Path, default=None,
                        help='write the retagged spans to this TSV')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the fix; 0 on success."""
    args = build_parser().parse_args(argv)
    files = sorted(hand_dir(args).glob('*/' + HAND_FILE))
    rows: List[Tuple[str, int, str, str]] = []
    old_labels: Dict[str, int] = collections.Counter()
    changed = 0
    for path in files:
        retagged, retags = retag_legend_headings(
            path.read_text(encoding='utf-8'))
        if not retags:
            continue
        changed += 1
        for retag in retags:
            old_labels[retag.old] += 1
            rows.append((path.parent.name, retag.line, retag.old,
                         ' '.join(retag.text.split())))
        if args.write:
            path.write_text(retagged, encoding='utf-8')
    if args.review is not None:
        with args.review.open('w', newline='', encoding='utf-8') as out:
            writer = csv.writer(out, delimiter='\t', lineterminator='\n')
            writer.writerow(REVIEW_HEADER)
            writer.writerows(rows)
    print(json.dumps({'files': len(files), 'changed': changed,
                      'spans': len(rows),
                      'old_labels': dict(sorted(old_labels.items())),
                      'written': args.write}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
