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
import collections
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_config import common_parser, get_env_config  # noqa: E402
from import_hand_labels import (  # noqa: E402
    DEFAULT_HAND_DIR,
    HAND_FILE,
    hand_dir,
)
from ingestors.hand_retag import RULES, retag_spans  # noqa: E402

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
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.write and get_env_config(cli_args=args).get('dry_run'):
        parser.error('--write and --dry-run contradict each other')
    root = hand_dir(args)
    files = sorted(root.glob('*/' + HAND_FILE))
    if not files:
        parser.error(f'no hand files in {root}')
    rules = [rule for rule in RULES
             if args.rules is None or rule.name in args.rules]
    old_labels: Dict[str, Dict[str, int]] = {
        rule.name: collections.Counter() for rule in rules}
    rows: List[Tuple[str, int, str, str, str, str]] = []
    changed = 0
    for path in files:
        # Bytes, because text mode would convert CRLF line ends.
        retagged, retags = retag_spans(
            path.read_bytes().decode('utf-8'), rules)
        if not retags:
            continue
        changed += 1
        for retag in retags:
            old_labels[retag.rule][retag.old] += 1
            rows.append((path.parent.name, retag.line, retag.rule,
                         retag.old, retag.new,
                         ' '.join(retag.text.split())))
        if args.write:
            path.write_bytes(retagged.encode('utf-8'))
    if args.review is not None:
        with args.review.open('w', newline='', encoding='utf-8') as out:
            writer = csv.writer(out, delimiter='\t', lineterminator='\n')
            writer.writerow(REVIEW_HEADER)
            writer.writerows(rows)
    print(json.dumps({'files': len(files), 'changed': changed,
                      'spans': len(rows),
                      'rules': {name: dict(sorted(counts.items()))
                                for name, counts in old_labels.items()},
                      'written': args.write}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
