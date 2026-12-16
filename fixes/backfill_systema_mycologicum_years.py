#!/usr/bin/env python3
"""Fill ``year`` on the three Systema mycologicum volumes (BHL title 5378).

BhlIngestor copies BHL's item ``Year``, and BHL gives none for these
items; the title says only "1821-[1832]" for the set, and so does the
Internet Archive ``date``.  The year comes from each volume's own title
page (IA OCR, 2026-12-08):

=======  ========  ==================================================
Item     Year      Title page
=======  ========  ==================================================
25498    1821      vol. 1, "MDCCCXXI"
25490    1822      vol. 2, sect. 1 "MDCCCXXII" (sect. 2 "MDCCCXXIII")
25330    1829      vol. 3, sect. 1 "MDCCCXXIX" (sect. 2 and Index 1832)
=======  ========  ==================================================

``year`` is the volume's first year, as BHL's item ``Year`` is.

Only a missing or blank ``year`` is written.  A different year already
on the document is reported and left alone.  Idempotent.

Usage: fixes/backfill_systema_mycologicum_years.py [--dry-run]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

SYSTEMA_TITLE_ID = '5378'

# BHL ItemID -> the volume's first year, from its title page.
VOLUME_YEARS: Dict[str, str] = {
    '25498': '1821',
    '25490': '1822',
    '25330': '1829',
}


def planned_year(doc: Dict[str, Any]) -> Optional[str]:
    """The year to write on ``doc``, or None if it needs none: not one
    of the three volumes, or ``year`` already set."""
    if doc.get('source') != 'bhl':
        return None
    year = VOLUME_YEARS.get(str(doc.get('bhl_item_id')))
    if year is None:
        return None
    if str(doc.get('year') or '').strip():
        return None
    return year


PAGE_SIZE = 100


def systema_docs(db: Any) -> Iterable[Dict[str, Any]]:
    """The BHL documents of title 5378, by Mango query (_find returns
    25 documents unless told otherwise)."""
    docs: List[Dict[str, Any]] = list(db.find(
        {'selector': {'source': 'bhl', 'bhl_title_id': SYSTEMA_TITLE_ID},
         'limit': PAGE_SIZE}))
    return docs


def backfill(
    db: Any,
    dry_run: bool = False,
    verbosity: int = 1,
) -> Dict[str, int]:
    """
    Write the year on each volume that lacks it.

    Returns counts: ``scanned``, ``written``, ``already_set`` (same
    year already there) and ``conflict`` (a different year there; left
    alone and reported).
    """
    from ingestors.timestamps import set_timestamps

    counts = {'scanned': 0, 'written': 0, 'already_set': 0, 'conflict': 0}
    for doc in systema_docs(db):
        counts['scanned'] += 1
        expected = VOLUME_YEARS.get(str(doc.get('bhl_item_id')))
        if expected is None:
            continue
        year = planned_year(doc)
        if year is None:
            stored = str(doc.get('year') or '').strip()
            if stored == expected:
                counts['already_set'] += 1
            else:
                counts['conflict'] += 1
                if verbosity >= 1:
                    print(f'  {doc["_id"]}: year {stored} already set, '
                          f'title page says {expected}; left alone',
                          file=sys.stderr)
            continue
        if verbosity >= 1:
            tag = '(DRY RUN) ' if dry_run else ''
            print(f'  {tag}{doc["_id"]} item {doc["bhl_item_id"]}: '
                  f'year {year}')
        if not dry_run:
            doc['year'] = year
            set_timestamps(doc)
            db.save(doc)
        counts['written'] += 1
    return counts


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """CLI entry point.  ``server`` replaces the CouchDB connection in
    tests."""
    import argparse

    from env_config import common_parser, get_env_config

    parser = argparse.ArgumentParser(
        description='Fill year on the three Systema mycologicum volumes '
                    '(BHL title 5378) from their title pages.',
        parents=[common_parser()],
    )
    args = parser.parse_args(argv)
    config = get_env_config(cli_args=args)
    verbosity = int(config.get('verbosity') or 1)

    if server is None:
        import couchdb
        server = couchdb.Server(config['couchdb_url'])
        if config.get('couchdb_username') and config.get('couchdb_password'):
            server.resource.credentials = (config['couchdb_username'],
                                           config['couchdb_password'])
    db_name = config.get('ingest_db_name') or 'skol_dev'
    if db_name not in server:
        print(f'error: database {db_name!r} not found', file=sys.stderr)
        return 2
    dry_run = bool(config.get('dry_run'))
    if verbosity >= 1:
        print(f'Target DB: {db_name} {"(DRY RUN)" if dry_run else ""}')
    counts = backfill(server[db_name], dry_run=dry_run, verbosity=verbosity)
    print()
    for key in ('scanned', 'written', 'already_set', 'conflict'):
        print(f'{key}: {counts[key]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
