#!/usr/bin/env python3
"""
Report how an ingest database's documents fall into the E6-eval
splits (Trello Em2xTM4Q, docs/plans/e6-eval-split.md).

Read-only: prints JSON with counts per split, by source and by
journal; documents without a DOI, by source; and DOIs shared by more
than one ingest document.

Usage::

    eval_split_report.py --ingest-db-name skol_dev
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from eval_split import (  # noqa: E402
    SPLIT_VERSION, Split, bucket, normalize_doi, split_of_bucket)

# How many shared DOIs the report lists by name.
SHARED_EXAMPLES = 20


def report(ingest: Any) -> Dict[str, Any]:
    """The split report for ``ingest``, which is only read.

    A document with no source or journal is counted under ``?``.
    """
    by_split: collections.Counter = collections.Counter()
    by_source: DefaultDict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter))
    by_journal: DefaultDict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter))
    no_doi: collections.Counter = collections.Counter()
    groups: DefaultDict[str, List[str]] = collections.defaultdict(list)
    documents = 0
    for row in ingest.view('_all_docs', include_docs=True):
        doc = row.doc
        if doc is None or doc['_id'].startswith('_design/'):
            continue
        documents += 1
        source = doc.get('source') or '?'
        key = normalize_doi(doc.get('doi'))
        if key is None:
            split = Split.TRAIN
            no_doi[source] += 1
        else:
            split = split_of_bucket(bucket(key))
            groups[key].append(doc['_id'])
        by_split[split.value] += 1
        by_source[source][split.value] += 1
        by_journal[doc.get('journal') or '?'][split.value] += 1
    shared = sorted((key, sorted(ids)) for key, ids in groups.items()
                    if len(ids) > 1)
    return {
        'split_version': SPLIT_VERSION,
        'documents': documents,
        'by_split': dict(by_split),
        'by_source': {k: dict(v) for k, v in by_source.items()},
        'by_journal': {k: dict(v) for k, v in by_journal.items()},
        'no_doi': dict(no_doi),
        'shared_dois': {
            'count': len(shared),
            'documents': sum(len(ids) for _key, ids in shared),
            'examples': [
                {'doi': key, 'split': split_of_bucket(bucket(key)).value,
                 'ingest_ids': ids}
                for key, ids in shared[:SHARED_EXAMPLES]],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    return argparse.ArgumentParser(
        parents=[common_parser()],
        description='Report how ingest documents fall into the E6-eval '
                    'splits (docs/plans/e6-eval-split.md).')


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """Print the report.  ``server`` (a couchdb.Server) is replaced in
    tests."""
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    if server is None:
        import couchdb

        server = couchdb.Server(config['couchdb_url'])
        server.resource.credentials = (config['couchdb_username'],
                                       config['couchdb_password'])
    print(json.dumps(report(server[config['ingest_db_name']]), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
