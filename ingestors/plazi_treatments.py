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

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

from lxml import etree

from eval_split import normalize_doi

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
# The document types GG-1 keeps.  Plazi serves identification keys
# under treatment IDs; the 2026-12-15 run met 17 of them.
DOC_TYPES = ('treatment', 'key')

# A facet a curator approved: IM.<facet>_approvedBy="<user>".
_APPROVED = re.compile(r'^IM\.(\w+)_approvedBy$')

# Ingest documents read per _all_docs request.
PAGE_SIZE = 1000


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
    doc_type: str = 'treatment'


@dataclass
class Wanted:
    """A treatment to fetch: its article's DOI and the ingest documents
    that list it."""
    doi: str
    ingest_ids: List[str]


def treatment_url(uuid: str, plazi_url: str = DEFAULT_PLAZI_URL) -> str:
    """The GG-XML URL of treatment ``uuid``; ValueError if ``uuid`` is
    not a Plazi treatment ID."""
    if not TREATMENT_ID.match(uuid):
        raise ValueError(f'not a Plazi treatment ID: {uuid!r}')
    return f'{plazi_url}/xml/{uuid}'


def _update_time(millis: Optional[str]) -> Optional[str]:
    """Plazi's ``updateTime`` (milliseconds since the epoch) as UTC ISO."""
    if millis is None or not millis.isdigit():
        return None
    when = datetime.fromtimestamp(int(millis) / 1000, timezone.utc)
    return when.isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def parse_treatment(xml: bytes) -> Treatment:
    """Read a treatment's GG-XML; ValueError if it is not well-formed,
    not a ``<document>`` of a type in ``DOC_TYPES``, or has no
    ``docId``.  Plazi serves identification keys (``docType="key"``)
    under treatment IDs, so a key is read as well."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True,
                             load_dtd=False, remove_comments=True)
    try:
        root = etree.fromstring(xml, parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError(f'not well-formed XML: {exc}') from exc
    if etree.QName(root).localname != 'document':
        raise ValueError(f'root is <{etree.QName(root).localname}>, '
                         'not <document>')
    doc_type = root.get('docType')
    if doc_type not in DOC_TYPES:
        raise ValueError(f'docType is {doc_type!r}, '
                         'not a treatment or key')
    assert doc_type is not None
    uuid = root.get('docId')
    if not uuid:
        raise ValueError('treatment has no docId')
    version = root.get('docVersion')
    facets = tuple(sorted(
        match.group(1) for match in
        (_APPROVED.match(name) for name, value in root.attrib.items()
         if value)
        if match))
    return Treatment(
        uuid=uuid,
        master_doc_id=root.get('masterDocId'),
        doc_version=int(version) if version and version.isdigit() else None,
        update_time=_update_time(root.get('updateTime')),
        checkin_user=root.get('checkinUser'),
        doi=normalize_doi(root.get('ID-DOI')),
        route=CURATED if facets else PENSOFT,
        approved_facets=facets,
        doc_type=doc_type)


def _documents(ingest: Any) -> Iterator[Dict[str, Any]]:
    """Every non-design document of ``ingest``, PAGE_SIZE per request."""
    start: Optional[str] = None
    while True:
        options: Dict[str, Any] = {'include_docs': True,
                                   'limit': PAGE_SIZE + 1}
        if start is not None:
            options['startkey'] = start
        rows = list(ingest.view('_all_docs', **options))
        for row in rows[:PAGE_SIZE]:
            doc = row.doc
            if doc is not None and not doc['_id'].startswith('_design/'):
                yield doc
        if len(rows) <= PAGE_SIZE:
            return
        start = rows[PAGE_SIZE].id


def wanted_treatments(ingest: Any) -> Dict[str, Wanted]:
    """Every treatment that ``ingest``'s documents list in a completed
    Plazi lookup, by treatment ID."""
    wanted: Dict[str, Wanted] = {}
    for doc in _documents(ingest):
        doi = normalize_doi(doc.get('doi'))
        plazi = doc.get('plazi')
        if (doi is None or not isinstance(plazi, dict)
                or 'looked_up_at' not in plazi
                or plazi.get('failed_at') or plazi.get('error')):
            continue
        uuids = plazi.get('uuids')
        if not isinstance(uuids, list):
            continue
        for uuid in uuids:
            if not isinstance(uuid, str) or not TREATMENT_ID.match(uuid):
                continue
            entry = wanted.setdefault(uuid, Wanted(doi, []))
            if doc['_id'] not in entry.ingest_ids:
                entry.ingest_ids.append(doc['_id'])
    return wanted


def needs_fetch(record: Optional[Dict[str, Any]], now: datetime,
                refetch_after_days: Optional[int] = None) -> bool:
    """Whether to fetch the treatment whose stored record is
    ``record``.

    A record without ``fetched_at`` is incomplete (an interrupted
    fetch) and is fetched again.
    """
    if record is None or 'error' in record or 'fetched_at' not in record:
        return True
    if refetch_after_days is None:
        return False
    fetched = datetime.fromisoformat(record['fetched_at'])
    return now - fetched > timedelta(days=refetch_after_days)


def fetch_one(uuid: str, wanted: Wanted, *, http_client: Any,
              store: Any, now: datetime,
              plazi_url: str = DEFAULT_PLAZI_URL) -> str:
    """Fetch one treatment into ``store``; return ``'fetched'`` or
    ``'error'``.

    The record is written first, then the XML, then ``fetched_at``,
    which marks the record complete.
    """
    url = treatment_url(uuid, plazi_url)
    existing = store.get(uuid)
    stamp = now.isoformat()

    def error(reason: str, detail: Optional[str]) -> str:
        if existing is not None and 'error' not in existing \
                and 'fetched_at' in existing:
            existing['last_error'] = {'error': reason, 'detail': detail,
                                      'failed_at': stamp}
            store.save(existing)
            return 'error'
        record: Dict[str, Any] = {
            '_id': uuid, 'uuid': uuid, 'doi': wanted.doi,
            'ingest_ids': list(wanted.ingest_ids), 'error': reason,
            'detail': detail, 'failed_at': stamp, 'url': url,
            'source': RECORD_SOURCE}
        if existing is not None:
            record['_rev'] = existing['_rev']
        store.save(record)
        return 'error'

    try:
        response = http_client.get(url)
    except Exception as exc:  # noqa: BLE001 - timeouts, DNS, refusals
        return error('request_error', type(exc).__name__)
    if response.status_code != 200:
        return error('http_status', str(response.status_code))
    xml = response.content
    try:
        treatment = parse_treatment(xml)
    except ValueError as exc:
        return error('not_treatment', str(exc)[:200])
    if treatment.uuid.upper() != uuid.upper():
        return error('uuid_mismatch', treatment.uuid)
    record = {
        '_id': uuid,
        'uuid': uuid,
        'doi': wanted.doi,
        'ingest_ids': list(wanted.ingest_ids),
        'master_doc_id': treatment.master_doc_id,
        'doc_version': treatment.doc_version,
        'update_time': treatment.update_time,
        'checkin_user': treatment.checkin_user,
        'xml_doi': treatment.doi,
        'route': treatment.route,
        'approved_facets': list(treatment.approved_facets),
        'doc_type': treatment.doc_type,
        'xml_digest': 'sha256:' + hashlib.sha256(xml).hexdigest(),
        'url': url,
        'source': RECORD_SOURCE,
    }
    if existing is not None:
        record['_rev'] = existing['_rev']
    store.save(record)
    store.put_attachment(record, xml, XML_ATTACHMENT, 'application/xml')
    # Re-read: the record now carries the attachment, which a save of
    # the old dict would drop.
    record = store[uuid]
    record['fetched_at'] = stamp
    store.save(record)
    return 'fetched'


def run(ingest: Any, store: Any, http_client: Any, *, now: datetime,
        refetch_after_days: Optional[int] = None,
        limit: Optional[int] = None, dry_run: bool = False,
        plazi_url: str = DEFAULT_PLAZI_URL) -> Dict[str, int]:
    """Fetch every wanted treatment that needs it.  Returns counts:
    ``wanted``, ``fetched``, ``skipped``, ``error`` and, on a dry run,
    ``would_fetch``.  ``store`` may be None on a dry run whose
    database does not exist yet."""
    wanted = wanted_treatments(ingest)
    counts = {'wanted': len(wanted), 'fetched': 0, 'skipped': 0,
              'error': 0}
    if dry_run:
        counts['would_fetch'] = 0
    attempted = 0
    for uuid in sorted(wanted):
        record = store.get(uuid) if store is not None else None
        if not needs_fetch(record, now, refetch_after_days):
            counts['skipped'] += 1
            continue
        if limit is not None and attempted >= limit:
            break
        attempted += 1
        if dry_run:
            counts['would_fetch'] += 1
            continue
        counts[fetch_one(uuid, wanted[uuid], http_client=http_client,
                         store=store, now=now, plazi_url=plazi_url)] += 1
    return counts
