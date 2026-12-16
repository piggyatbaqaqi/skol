#!/usr/bin/env python3
"""
Repair ``article.pdf`` attachments that aren't PDFs in an ingest
database (Trello Y4Anwky7; ingestors/attachment_repair.py).

A dry run unless ``--write`` is given.  Production runs are the
operator's.

Usage::

    repair_attachments.py --ingest-db-name skol_dev [--write]
        [--doc-id ID,ID] [--limit N] [--verbosity 3]

``--verbosity 3`` reports progress on stderr every 1000 documents.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from ingestors.attachment_repair import (  # noqa: E402
    format_progress, run)

# --verbosity at which progress goes to stderr.
PROGRESS_VERBOSITY = 3


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description="Repair article.pdf attachments that aren't PDFs "
                    '(Trello Y4Anwky7).  A dry run unless --write.')
    parser.add_argument(
        '--write', action='store_true',
        help='Write the repairs (default: report only).')
    return parser


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """Repair and print the counts.  ``server`` (a couchdb.Server) is
    replaced in tests."""
    parser = build_parser()
    args = parser.parse_args(argv)
    config = get_env_config(cli_args=args)
    if args.write and config.get('dry_run'):
        parser.error('--write and --dry-run contradict each other')
    if server is None:
        import couchdb
        server = couchdb.Server(config['couchdb_url'])
        server.resource.credentials = (config['couchdb_username'],
                                       config['couchdb_password'])
    db = server[config['ingest_db_name']]
    started = time.monotonic()

    def show(progress: Dict[str, int]) -> None:
        print(format_progress(progress, time.monotonic() - started),
              file=sys.stderr, flush=True)

    counts = run(db, write=args.write,
                 now=datetime.now(timezone.utc).isoformat(),
                 doc_ids=config.get('doc_ids'), limit=config.get('limit'),
                 progress=(show if int(config.get('verbosity') or 0)
                           >= PROGRESS_VERBOSITY else None))
    print(json.dumps({'ingest_db': config['ingest_db_name'], **counts},
                     indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
