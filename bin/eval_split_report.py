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

# How many shared DOIs the report lists by name.
SHARED_EXAMPLES = 20


def report(ingest: Any) -> Dict[str, Any]:
    """The split report for ``ingest``.  (Not yet implemented.)"""
    raise NotImplementedError('report: E6-eval-1')


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    return argparse.ArgumentParser(
        parents=[common_parser()],
        description='Report how ingest documents fall into the E6-eval '
                    'splits (docs/plans/e6-eval-split.md).')


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """Print the report.  ``server`` (a couchdb.Server) is replaced in
    tests.  (Not yet implemented.)"""
    raise NotImplementedError('main: E6-eval-1')


if __name__ == '__main__':
    sys.exit(main())
