#!/usr/bin/env python3
"""
Retag spans of the hand files by rule.

Runs the rules of ``ingestors/hand_retag.py`` (all of them, or those
named with ``--rule``) over every hand file (``--hand-dir``, else
``HAND_DIR``, else ~/lab/skol/skol_ann_merged_processed).  Only labels
change; the rest of each file is unchanged, byte for byte.  A dry run
unless ``--write``; ``--review PATH`` writes the retagged spans as a
TSV (training id, line, rule, old label, new label, text).  A second
run finds nothing to do.

Prints a JSON report: files read, files changed, spans retagged, the
old labels counted under each rule, and whether the files were written.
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
from ingestors.hand_retag import RULES  # noqa: E402

REVIEW_HEADER = ('training_id', 'line', 'rule', 'old_label', 'new_label',
                 'text')


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Retag spans of the hand files by rule.  A dry run '
                    'unless --write.',
        epilog='rules:\n' + '\n'.join(
            f'  {rule.name} -> {rule.target}: {rule.description}'
            for rule in RULES))
    parser.add_argument('--rule', action='append', dest='rules',
                        choices=[rule.name for rule in RULES],
                        help='run only this rule; repeatable (default: '
                             'every rule)')
    parser.add_argument('--hand-dir', type=Path, default=None,
                        help='the hand files (default: HAND_DIR, else '
                             f'{DEFAULT_HAND_DIR})')
    parser.add_argument('--write', action='store_true',
                        help='rewrite the files (default: report only)')
    parser.add_argument('--review', type=Path, default=None,
                        help='write the retagged spans to this TSV')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the rules; 0 on success.  --write with a dry run, or a
    directory without hand files, is a usage error."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
