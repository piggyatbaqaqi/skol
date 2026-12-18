#!/usr/bin/env python3
"""
Import the hand-v2 YEDDA files into the label store (E6-3b-3, Trello
0XuewG4o; ingestors/label_store.py).

Reads every ``<training id>/article.txt.ann`` under the hand directory
(``--hand-dir``, else ``HAND_DIR``, else
``~/lab/skol/skol_ann_merged_processed``), carries its spans onto the
document's blocks (ingestors/hand_transfer.py) and writes the records.
``skol_training`` maps a training id to its ingest id;
``skol_training_v2`` says which documents are gold.

A label outside the label set stops the run before anything is
written, after every file has been read, so the report lists them all
(operator, 2026-12-17).  A file whose document has no structure record
yet is reported and left for a later run.  A file already imported
from the same source onto the same document is skipped; one that
changed is reported as a conflict and not written, since the store
holds the edits after the import.

A dry run unless ``--write`` is given.

Usage::

    import_hand_labels.py [--hand-dir DIR] [--write]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, List, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser  # noqa: E402
from ingestors.label_store import HAND_V2, LABEL_STORE_DB  # noqa: E402
from ingestors.structure_store import DOCUMENTS_DB  # noqa: E402

DEFAULT_HAND_DIR = Path.home() / 'lab/skol/skol_ann_merged_processed'
HAND_FILE = 'article.txt.ann'
TRAINING_DB = 'skol_training'
GOLDEN_DB = 'skol_training_v2'


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Import the hand-v2 YEDDA files into the label '
                    'store.  A dry run unless --write.')
    parser.add_argument('--hand-dir', type=Path, default=None,
                        help='the hand files (default: HAND_DIR, else '
                             f'{DEFAULT_HAND_DIR})')
    parser.add_argument('--label-set', default=HAND_V2,
                        help=f'label set of the files (default {HAND_V2})')
    parser.add_argument('--label-store-db', default=LABEL_STORE_DB,
                        help=f'default {LABEL_STORE_DB}')
    parser.add_argument('--documents-db', default=DOCUMENTS_DB,
                        help=f'structure records (default {DOCUMENTS_DB})')
    parser.add_argument('--training-db', default=TRAINING_DB,
                        help='maps training ids to ingest ids '
                             f'(default {TRAINING_DB})')
    parser.add_argument('--golden-db', default=GOLDEN_DB,
                        help=f'says which are gold (default {GOLDEN_DB})')
    parser.add_argument('--write', action='store_true',
                        help='write the records (default: report only)')
    return parser


def main(argv: Optional[List[str]] = None, server: Any = None,
         now: Optional[str] = None) -> int:
    """Import and print the report.  ``server`` (a couchdb.Server) and
    ``now`` are replaced in tests."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
