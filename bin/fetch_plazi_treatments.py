#!/usr/bin/env python3
"""
Fetch Plazi's GG-XML treatments of the ingest database's articles into
``skol_plazi_treatments_inbound`` (GG-1, Trello 4zg4svLS;
docs/plans/gg-xml-target.md §2.5).

Plazi is a small community service: requests go through the shared
rate-limited client, 1-2 s apart by default, with a generic
User-Agent.  Production runs are the operator's.

Usage::

    fetch_plazi_treatments.py --ingest-db-name skol_dev [--dry-run]
        [--limit N] [--refetch-after-days N]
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

from env_config import common_parser  # noqa: E402,F401
from ingestors.plazi_treatments import TREATMENTS_DB, run  # noqa: E402,F401
from ingestors.rate_limited_client import (  # noqa: E402,F401
    RateLimitedHttpClient)

USER_AGENT = 'skol-research/0.1'
DEFAULT_RATE_LIMIT_MIN_MS = 1000
DEFAULT_RATE_LIMIT_MAX_MS = 2000

# Overrides the treatments database name below the flag.
TREATMENTS_DB_ENV = 'PLAZI_TREATMENTS_INBOUND_DB'


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None, server: Any = None,
         http_client: Any = None) -> int:
    """Fetch and print the counts.  ``server`` (a couchdb.Server) and
    ``http_client`` are replaced in tests."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
