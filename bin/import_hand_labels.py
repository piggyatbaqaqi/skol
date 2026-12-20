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
    import_hand_labels.py --check-labels    # labels only, in seconds
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from ingestors.hand_labels import (  # noqa: E402
    HandFile, UnknownLabelError, read_yedda)
from ingestors.hand_transfer import transfer  # noqa: E402
from ingestors.label_store import (  # noqa: E402
    CONFLICT, HAND_V2, LABEL_STORE_DB, REPLACE, REVIEW_LAYER, SKIP,
    hand_records,
    plan_import)
from ingestors.structure_store import (  # noqa: E402
    DOCUMENTS_DB, load_document)
from skol_classifier.label_set import load_label_set  # noqa: E402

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
    parser.add_argument('--replace', action='store_true',
                        help='overwrite records imported from an older '
                             'version of a hand file, unless the store '
                             'has edited them')
    parser.add_argument('--check-labels', action='store_true',
                        help='only check the files\' labels against the '
                             'label set; no CouchDB, no alignment')
    return parser


def hand_dir(args: argparse.Namespace) -> Path:
    """--hand-dir, else HAND_DIR, else the default."""
    if args.hand_dir is not None:
        return Path(args.hand_dir)
    env = os.environ.get('HAND_DIR')
    return Path(env) if env else DEFAULT_HAND_DIR


def read_all(root: Path, tags: Any
             ) -> Tuple[List[Tuple[str, bytes, HandFile]], List[str]]:
    """Every hand file under ``root``, in training-id order, and every
    unknown label as ``<training id> line <n>: <label>``."""
    files: List[Tuple[str, bytes, HandFile]] = []
    unknown: List[str] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        path = folder / HAND_FILE
        if not path.is_file():
            continue
        data = path.read_bytes()
        try:
            files.append((folder.name, data,
                          read_yedda(data.decode('utf-8'), tags)))
        except UnknownLabelError as error:
            unknown.extend(f'{folder.name} line {line}: {label}'
                           for line, label in error.labels)
    return files, unknown


def _server(config: Dict[str, Any]) -> Any:
    import couchdb

    server = couchdb.Server(config['couchdb_url'])
    server.resource.credentials = (config['couchdb_username'],
                                   config['couchdb_password'])
    return server


def main(argv: Optional[List[str]] = None, server: Any = None,
         now: Optional[str] = None) -> int:
    """Import and print the report.  ``server`` (a couchdb.Server) and
    ``now`` are replaced in tests."""
    parser = build_parser()
    args = parser.parse_args(argv)
    config = get_env_config(cli_args=args)
    if args.write and config.get('dry_run'):
        parser.error('--write and --dry-run contradict each other')
    if args.check_labels and args.write:
        parser.error('--check-labels and --write contradict each other')
    if args.check_labels and args.replace:
        parser.error('--check-labels and --replace contradict each other')
    label_set = load_label_set(args.label_set)
    files, unknown = read_all(hand_dir(args), label_set.tags)
    if args.check_labels:
        print(json.dumps({
            'check_labels': True, 'label_set': label_set.version,
            'files': len(files) + len({line.split(' ', 1)[0]
                                       for line in unknown}),
            'unknown': unknown}, indent=2))
        return 1 if unknown else 0
    if unknown:
        print(f'{len(unknown)} labels outside {label_set.version}; '
              'nothing written:', file=sys.stderr)
        for line in unknown:
            print(f'  {line}', file=sys.stderr)
        return 1
    if server is None:
        server = _server(config)
    training = server[args.training_db]
    golden_db = server[args.golden_db]
    documents = server[args.documents_db]
    store = (server[args.label_store_db]
             if args.label_store_db in server else None)
    recorded_at = now or datetime.now(timezone.utc).isoformat()

    blocks: Dict[str, int] = collections.Counter()
    missing: List[Dict[str, str]] = []
    conflicts: List[str] = []
    imported = skipped = replaced = orphans = page_markers = 0
    for training_id, data, hand in files:
        entry = training.get(training_id)
        if entry is None:
            missing.append({'training_id': training_id,
                            'reason': f'not in {args.training_db}'})
            continue
        ingest_id = entry.get('skol_dev_id')
        if not ingest_id:
            missing.append({'training_id': training_id,
                            'reason': 'no skol_dev_id'})
            continue
        document_record = documents.get(ingest_id)
        if document_record is None:
            missing.append({'training_id': training_id,
                            'reason': 'no structure record'})
            continue
        document = load_document(documents, ingest_id)
        if document is None:
            missing.append({
                'training_id': training_id,
                'reason': f'no document (route {document_record["route"]})'})
            continue
        result = transfer(hand, document)
        golden = bool((golden_db.get(training_id) or {}).get('is_golden'))
        records = hand_records(
            ingest_id, document, document_record, result,
            label_set=label_set, training_id=training_id,
            source_digest=hashlib.sha256(data).hexdigest(),
            golden=golden, recorded_at=recorded_at)
        existing = [store.get(r['_id']) if store is not None else None
                    for r in records]
        plans = [plan_import(old, r, replace=args.replace)
                 for old, r in zip(existing, records)]
        if CONFLICT in plans:
            conflicts.append(training_id)
            continue
        if all(plan == SKIP for plan in plans):
            skipped += 1
            continue
        if REPLACE in plans:
            replaced += 1
        for block in result.blocks:
            blocks[block.outcome] += 1
        review = next(r for r in records if r['layer'] == REVIEW_LAYER)
        orphans += len(review['orphans'])
        page_markers += review['page_markers']
        imported += 1
        if args.write:
            if store is None:
                store = server.create(args.label_store_db)
            for record, plan, old in zip(records, plans, existing):
                if plan == REPLACE:
                    assert old is not None    # REPLACE needs a record
                    store.save(dict(record, _rev=old['_rev']))
                elif plan != SKIP:
                    store.save(record)
    print(json.dumps({
        'dry_run': not args.write, 'label_set': label_set.version,
        'files': len(files), 'imported': imported, 'skipped': skipped,
        'replaced': replaced,
        'missing': missing, 'conflicts': conflicts,
        'blocks': dict(blocks), 'orphans': orphans,
        'page_markers': page_markers}, indent=2))
    return 1 if conflicts else 0


if __name__ == '__main__':
    sys.exit(main())
