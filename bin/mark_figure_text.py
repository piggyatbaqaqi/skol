#!/usr/bin/env python3
"""
Split figure text off the hand files' Figure-caption spans.

OCR of a figure page reads the picture too, and the hand files carry
that text at the top of the caption span.  This moves it into a
``Figure-text`` span of its own (``ingestors.figure_text``) in every
hand file (``--hand-dir``, else ``HAND_DIR``, else
~/lab/skol/skol_ann_merged_processed), so a person confirms only the
new spans.  A dry run unless ``--write``; ``--review PATH`` writes the
new spans as a TSV (training id, line, text) to check them by.  A
second run finds nothing to do.

Prints a JSON report: files read, files changed, spans made, and
whether the files were written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_config import common_parser  # noqa: E402
from import_hand_labels import DEFAULT_HAND_DIR  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Split figure text off the hand files\' '
                    'Figure-caption spans.  A dry run unless --write.')
    parser.add_argument('--hand-dir', type=Path, default=None,
                        help='the hand files (default: HAND_DIR, else '
                             f'{DEFAULT_HAND_DIR})')
    parser.add_argument('--write', action='store_true',
                        help='rewrite the files (default: report only)')
    parser.add_argument('--review', type=Path, default=None,
                        help='write the new Figure-text spans to this '
                             'TSV')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the pass; 0 on success."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
