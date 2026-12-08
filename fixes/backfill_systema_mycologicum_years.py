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
    raise NotImplementedError


def systema_docs(db: Any) -> Iterable[Dict[str, Any]]:
    """The BHL documents of title 5378, by Mango query."""
    raise NotImplementedError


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
    raise NotImplementedError


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """CLI entry point.  ``server`` replaces the CouchDB connection in
    tests."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
