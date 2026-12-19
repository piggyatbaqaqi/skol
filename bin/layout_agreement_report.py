#!/usr/bin/env python3
"""
Report how the OCR engines' own block roles agree with the hand layout
labels in the label store (E6-2's "measure first", Trello m3Cju1oG).

Read-only.  For every document with hand labels, loads its current
structure record, compares each labelled block's engine role with its
hand label (ingestors/layout_agreement.py), and prints JSON: scores per
layout tag, per route (engine), overall and per E6-eval split; the
documents whose labels no longer match their blocks (stale) or whose
structure record is gone (missing); and the first disagreements.

Usage::

    layout_agreement_report.py
    layout_agreement_report.py --examples 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser  # noqa: E402
from ingestors.label_store import HAND_V2, LABEL_STORE_DB  # noqa: E402
from ingestors.structure_store import DOCUMENTS_DB  # noqa: E402
from skol_classifier.label_set import LabelSet  # noqa: E402

# How many disagreements the report lists by default.
EXAMPLES = 20


def report(store: Any, documents: Any, ingest: Any, *,
           label_set: LabelSet, origin: str,
           examples: int) -> Dict[str, Any]:
    """The agreement report.  ``store``, ``documents`` and ``ingest``
    (the label store, the structure store and the ingest database) are
    only read."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Report how OCR engine block roles agree with hand '
                    'layout labels (E6-2).')
    parser.add_argument('--label-store-db', default=LABEL_STORE_DB,
                        help=f'label store (default {LABEL_STORE_DB})')
    parser.add_argument('--documents-db', default=DOCUMENTS_DB,
                        help=f'structure store (default {DOCUMENTS_DB})')
    parser.add_argument('--label-set', default=HAND_V2,
                        help=f'label set version (default {HAND_V2})')
    parser.add_argument('--origin', default=HAND_V2,
                        help=f'label origin (default {HAND_V2})')
    parser.add_argument('--examples', type=int, default=EXAMPLES,
                        help='disagreements to list '
                             f'(default {EXAMPLES})')
    return parser


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """Print the report.  ``server`` (a couchdb.Server) is replaced in
    tests."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
