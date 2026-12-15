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
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterator, List, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from eval_split import normalize_doi  # noqa: E402

# Documents read per _all_docs request.
PAGE_SIZE = 1000

# The by_proxy_route keys.
TAXPUB_ROUTE = 'pensoft (TaxPub)'
OTHER_ROUTE = 'other'

# The plazi_uuids key for the total over all journals.
ALL_JOURNALS = '__all__'

_YEAR = re.compile(r'\d{4}')


def doc_state(doc: Dict[str, Any]) -> str:
    """The lookup state of ``doc``: one of the five in the module
    docstring."""
    if normalize_doi(doc.get('doi')) is None:
        return 'no_doi'
    plazi = doc.get('plazi')
    if not isinstance(plazi, dict):
        return 'not_checked'
    if plazi.get('failed_at') or plazi.get('error'):
        return 'failed'
    if 'looked_up_at' not in plazi:
        return 'not_checked'
    return 'hit' if plazi.get('uuids') else 'none'


def decade(doc: Dict[str, Any]) -> str:
    """The decade of ``doc``'s publication, e.g. ``'2010s'``, or
    ``'?'``.

    The first four-digit run of ``year``, else of ``publication_date``.
    """
    for field in ('year', 'publication_date'):
        match = _YEAR.search(str(doc.get(field) or ''))
        if match:
            return f'{match.group(0)[:3]}0s'
    return '?'


def _documents(ingest: Any, page_size: int) -> Iterator[Dict[str, Any]]:
    """Every non-design document of ``ingest``, ``page_size`` per
    request."""
    start: Optional[str] = None
    while True:
        options: Dict[str, Any] = {'include_docs': True,
                                   'limit': page_size + 1}
        if start is not None:
            options['startkey'] = start
        rows = list(ingest.view('_all_docs', **options))
        for row in rows[:page_size]:
            doc = row.doc
            if doc is not None and not doc['_id'].startswith('_design/'):
                yield doc
        if len(rows) <= page_size:
            return
        start = rows[page_size].id


def report(ingest: Any, page_size: int = PAGE_SIZE) -> Dict[str, Any]:
    """The coverage report for ``ingest``, which is only read.

    A document with no journal is counted under ``?``.
    """
    total: collections.Counter = collections.Counter()
    by_journal: DefaultDict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter))
    by_decade: DefaultDict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter))
    by_route: DefaultDict[str, collections.Counter] = (
        collections.defaultdict(collections.Counter))
    treatments: collections.Counter = collections.Counter()
    sources: collections.Counter = collections.Counter()
    for doc in _documents(ingest, page_size):
        state = doc_state(doc)
        journal = doc.get('journal') or '?'
        route = (TAXPUB_ROUTE if doc.get('xml_format') == 'taxpub'
                 else OTHER_ROUTE)
        total[state] += 1
        by_journal[journal][state] += 1
        by_decade[decade(doc)][state] += 1
        by_route[route][state] += 1
        plazi = doc.get('plazi')
        if isinstance(plazi, dict):
            sources[plazi.get('source') or '?'] += 1
        if state == 'hit':
            count = len(doc['plazi']['uuids'])
            treatments[journal] += count
            treatments[ALL_JOURNALS] += count
    return {
        'database': ingest.name,
        'total': dict(total),
        'documents': sum(total.values()),
        'stamp_sources': dict(sources),
        'by_proxy_route': {k: dict(v) for k, v in by_route.items()},
        'by_decade': {k: dict(v) for k, v in sorted(by_decade.items())},
        'by_journal': {k: dict(v) for k, v in by_journal.items()},
        'plazi_uuids': dict(treatments),
    }


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    return argparse.ArgumentParser(
        parents=[common_parser()],
        description='Report how much of an ingest database Plazi holds '
                    '(docs/plans/gg-xml-target.md §2.4).')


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
