#!/usr/bin/env python3
"""
Fetch Plazi's GG-XML treatments of the ingest database's articles into
``skol_plazi_treatments_inbound`` (GG-1, Trello 4zg4svLS;
docs/plans/gg-xml-target.md §2.5).

Plazi is a small community service: requests go through the shared
rate-limited client, 1-2 s apart by default, identified by SKOL's
User-Agent (ingestors/user_agent.py).  Production runs are the operator's.

Usage::

    fetch_plazi_treatments.py --ingest-db-name skol_dev [--dry-run]
        [--limit N] [--refetch-after-days N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from ingestors.plazi_treatments import (  # noqa: E402
    DEFAULT_PLAZI_URL, TREATMENTS_DB, run)
from ingestors.rate_limited_client import (  # noqa: E402
    RateLimitedHttpClient)
from ingestors.user_agent import skol_user_agent  # noqa: E402

DEFAULT_RATE_LIMIT_MIN_MS = 1000
DEFAULT_RATE_LIMIT_MAX_MS = 2000

# Overrides the treatments database name below the flag.
TREATMENTS_DB_ENV = 'PLAZI_TREATMENTS_INBOUND_DB'


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description="Fetch Plazi's GG-XML treatments of the ingest "
                    'articles (docs/plans/gg-xml-target.md §2.5).')
    parser.add_argument(
        '--treatments-db', default=None,
        help=f'Database to write (default: ${TREATMENTS_DB_ENV}, '
             f'else {TREATMENTS_DB}).')
    parser.add_argument(
        '--plazi-url', default=DEFAULT_PLAZI_URL,
        help=f'Plazi GgServer root (default: {DEFAULT_PLAZI_URL}).')
    parser.add_argument(
        '--refetch-after-days', type=int, default=None,
        help='Also re-fetch treatments fetched more than N days ago '
             '(default: never).')
    parser.add_argument(
        '--rate-limit-min-ms', type=int, default=DEFAULT_RATE_LIMIT_MIN_MS,
        help=f'Minimum delay between requests '
             f'(default: {DEFAULT_RATE_LIMIT_MIN_MS}).')
    parser.add_argument(
        '--rate-limit-max-ms', type=int, default=DEFAULT_RATE_LIMIT_MAX_MS,
        help=f'Maximum delay between requests '
             f'(default: {DEFAULT_RATE_LIMIT_MAX_MS}).')
    return parser


def main(argv: Optional[List[str]] = None, server: Any = None,
         http_client: Any = None) -> int:
    """Fetch and print the counts.  ``server`` (a couchdb.Server) and
    ``http_client`` are replaced in tests."""
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    dry_run = bool(config.get('dry_run'))
    if server is None:
        import couchdb

        server = couchdb.Server(config['couchdb_url'])
        server.resource.credentials = (config['couchdb_username'],
                                       config['couchdb_password'])
    ingest = server[config['ingest_db_name']]
    name = (args.treatments_db or os.environ.get(TREATMENTS_DB_ENV)
            or TREATMENTS_DB)
    if name in server:
        store = server[name]
    else:
        store = None if dry_run else server.create(name)
    if http_client is None:
        http_client = RateLimitedHttpClient(
            user_agent=skol_user_agent(),
            rate_limit_min_ms=args.rate_limit_min_ms,
            rate_limit_max_ms=args.rate_limit_max_ms,
            verbosity=int(config.get('verbosity', 1) or 0))
    counts = run(ingest, store, http_client,
                 now=datetime.now(timezone.utc),
                 refetch_after_days=args.refetch_after_days,
                 limit=config.get('limit'), dry_run=dry_run,
                 plazi_url=args.plazi_url)
    print(json.dumps({'treatments_db': name, **counts}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
