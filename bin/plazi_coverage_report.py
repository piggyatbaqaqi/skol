#!/usr/bin/env python3
"""
Report how much of an ingest database Plazi's TreatmentBank holds
(GG-0, Trello MFjszHCN; docs/plans/gg-xml-target.md §2.4).

Read-only.  Reads the ``plazi`` stamps that backfill_plazi_uuids.py
writes and prints JSON: documents by lookup state, overall and by
journal, decade and proxy route (TaxPub XML or not); stamp sources;
and the number of Plazi treatments per journal.

Lookup states:

- ``no_doi``: no valid DOI, so never looked up;
- ``not_checked``: a DOI, but no completed lookup;
- ``failed``: the last lookup failed;
- ``hit``: Plazi holds treatments for the article;
- ``none``: Plazi holds none.

Usage::

    plazi_coverage_report.py --ingest-db-name skol_dev > coverage.json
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

# Documents read per _all_docs request.
PAGE_SIZE = 1000

# The by_proxy_route keys.
TAXPUB_ROUTE = 'pensoft (TaxPub)'
OTHER_ROUTE = 'other'

# The plazi_uuids key for the total over all journals.
ALL_JOURNALS = '__all__'


def doc_state(doc: Dict[str, Any]) -> str:
    """The lookup state of ``doc``: one of the five in the module
    docstring."""
    raise NotImplementedError


def decade(doc: Dict[str, Any]) -> str:
    """The decade of ``doc``'s publication, e.g. ``'2010s'``, or
    ``'?'``."""
    raise NotImplementedError


def report(ingest: Any, page_size: int = PAGE_SIZE) -> Dict[str, Any]:
    """The coverage report for ``ingest``, which is only read."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    return argparse.ArgumentParser(
        parents=[common_parser()],
        description='Report how much of an ingest database Plazi holds '
                    '(docs/plans/gg-xml-target.md §2.4).')


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """Print the report.  ``server`` (a couchdb.Server) is replaced in
    tests."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
