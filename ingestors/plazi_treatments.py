"""
Fetch and keep Plazi's GG-XML treatments of articles SKOL holds (GG-1,
Trello 4zg4svLS; docs/plans/gg-xml-target.md §2.5).

The treatments are a *reading* of articles already in the ingest
database, not a source: they go in their own database
(``skol_plazi_treatments_inbound``), one document per treatment,
keyed by Plazi's treatment ID, with the XML as an attachment.  The
ingest documents' ``plazi.uuids`` stamps (bin/backfill_plazi_uuids.py)
say which treatments to fetch.

A treatment is fetched when it has no record, when its record is an
error, or when ``refetch_after_days`` is given and the record is older.
A failed re-fetch never replaces a good record; it is noted on it as
``last_error``.

Downloaded XML is untrusted: parsed with no entity resolution and no
network access.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# The database GG-1 writes (operator, 2026-12-14).
TREATMENTS_DB = 'skol_plazi_treatments_inbound'

# The attachment holding a treatment's GG-XML as fetched.
XML_ATTACHMENT = 'treatment.xml'

DEFAULT_PLAZI_URL = 'https://tb.plazi.org/GgServer'

# Stamped on every record, so a later change of method is visible.
RECORD_SOURCE = 'plazi:GgServer:xml:v1'

# Plazi treatment IDs: 32 hexadecimal digits.
TREATMENT_ID = re.compile(r'^[0-9A-Fa-f]{32}$')

# Routes into Plazi (gg-xml-target.md §2.2).
CURATED = 'curated'
PENSOFT = 'pensoft'


@dataclass(frozen=True)
class Treatment:
    """What a treatment's GG-XML says about itself."""
    uuid: str
    master_doc_id: Optional[str]
    doc_version: Optional[int]
    update_time: Optional[str]
    checkin_user: Optional[str]
    doi: Optional[str]
    route: str
    approved_facets: Tuple[str, ...]


@dataclass
class Wanted:
    """A treatment to fetch: its article's DOI and the ingest documents
    that list it."""
    doi: str
    ingest_ids: List[str]


def treatment_url(uuid: str, plazi_url: str = DEFAULT_PLAZI_URL) -> str:
    """The GG-XML URL of treatment ``uuid``; ValueError if ``uuid`` is
    not a Plazi treatment ID."""
    raise NotImplementedError


def parse_treatment(xml: bytes) -> Treatment:
    """Read a treatment's GG-XML; ValueError if it is not well-formed,
    not a ``<document docType="treatment">``, or has no ``docId``."""
    raise NotImplementedError


def wanted_treatments(ingest: Any) -> Dict[str, Wanted]:
    """Every treatment that ``ingest``'s documents list in a completed
    Plazi lookup, by treatment ID."""
    raise NotImplementedError


def needs_fetch(record: Optional[Dict[str, Any]], now: datetime,
                refetch_after_days: Optional[int] = None) -> bool:
    """Whether to fetch the treatment whose stored record is
    ``record``."""
    raise NotImplementedError


def fetch_one(uuid: str, wanted: Wanted, *, http_client: Any,
              store: Any, now: datetime,
              plazi_url: str = DEFAULT_PLAZI_URL) -> str:
    """Fetch one treatment into ``store``; return ``'fetched'`` or
    ``'error'``."""
    raise NotImplementedError


def run(ingest: Any, store: Any, http_client: Any, *, now: datetime,
        refetch_after_days: Optional[int] = None,
        limit: Optional[int] = None, dry_run: bool = False,
        plazi_url: str = DEFAULT_PLAZI_URL) -> Dict[str, int]:
    """Fetch every wanted treatment that needs it.  Returns counts:
    ``wanted``, ``fetched``, ``skipped``, ``error`` and, on a dry run,
    ``would_fetch``."""
    raise NotImplementedError
