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
import dataclasses
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

from env_config import common_parser  # noqa: E402
from import_hand_labels import DEFAULT_HAND_DIR  # noqa: E402

# The tag a legend heading gets.
FIGURE_CAPTION = 'Figure-caption'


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
    raise NotImplementedError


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
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
