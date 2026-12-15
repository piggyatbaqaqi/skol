"""Tests for ingestors/plazi_treatments.py (GG-1)."""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.fake_couchdb import FakeDatabase  # noqa: E402
from ingestors.plazi_treatments import (  # noqa: E402
    CURATED, DEFAULT_PLAZI_URL, PENSOFT, RECORD_SOURCE, XML_ATTACHMENT,
    Treatment, Wanted, fetch_one, needs_fetch, parse_treatment, run,
    treatment_url, wanted_treatments)

FIXTURES = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' \
    / 'plazi'

# Real treatments, fetched 2026-12-14.
# Pensoft route, MycoKeys; ID-DOI written as a dx.doi.org URL.
PENSOFT_ID = '54496DA047999E86D24CD1B3B71B163D'
PENSOFT_DOI = '10.3897/mycokeys.38.25427'
# Curated route, Persoonia; seven facets approved.
CURATED_ID = '03E587A1FFB1E93AFCAF647B8FFD8B92'
CURATED_DOI = '10.3114/persoonia.2025.54.07'
# Pensoft route, MycoKeys.
OTHER_ID = '2757D973FE1557F7B635D27D8BFFAA59'
OTHER_DOI = '10.3897/mycokeys.127.174823'
# Curated route, Persoonia; an identification key, docType="key".
KEY_ID = '9C19878F706EFFD4FF7617C4FAA4B5A3'
KEY_DOI = '10.3114/persoonia.2025.54.01'

# GG-1 rerun, 2026-12-15: 17 keys refused as not_treatment.
_KEYS = pytest.mark.xfail(strict=True, reason='docType="key" not accepted yet')

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)


def _xml(uuid: str) -> bytes:
    return (FIXTURES / f'{uuid}.xml').read_bytes()


class _Response:
    def __init__(self, status_code: int, content: bytes = b'') -> None:
        self.status_code = status_code
        self.content = content


class _Http:
    """Serves the fixtures by URL; records the URLs requested."""

    def __init__(self, overrides: Optional[Dict[str, Any]] = None) -> None:
        self.requested: List[str] = []
        self.overrides = overrides or {}

    def get(self, url: str, **_kwargs: Any) -> _Response:
        self.requested.append(url)
        uuid = url.rsplit('/', 1)[-1]
        if uuid in self.overrides:
            result = self.overrides[uuid]
            if isinstance(result, Exception):
                raise result
            assert isinstance(result, _Response)
            return result
        path = FIXTURES / f'{uuid}.xml'
        if not path.exists():
            return _Response(404)
        return _Response(200, path.read_bytes())


def _attachment(store: FakeDatabase, uuid: str) -> bytes:
    blob = store.get_attachment(uuid, XML_ATTACHMENT)
    assert blob is not None
    return blob.read()


def _hit(*uuids: str) -> Dict[str, Any]:
    return {'uuids': list(uuids), 'looked_up_at': '2026-12-01T00:00:00Z',
            'source': 'plazi:GgServer:srsStats:v1'}


# --- treatment_url ---------------------------------------------------------

def test_treatment_url() -> None:
    assert treatment_url(CURATED_ID) == \
        f'{DEFAULT_PLAZI_URL}/xml/{CURATED_ID}'
    assert treatment_url(CURATED_ID, 'http://plazi.test/Gg') == \
        f'http://plazi.test/Gg/xml/{CURATED_ID}'


@pytest.mark.parametrize('bad', [
    '', '03E587A1', '../../etc/passwd', f'{CURATED_ID}?x=1',
    f'{CURATED_ID}0', 'G' * 32])
def test_treatment_url_refuses_anything_but_a_treatment_id(bad: str) -> None:
    with pytest.raises(ValueError):
        treatment_url(bad)


# --- parse_treatment -------------------------------------------------------

def test_parse_a_pensoft_treatment() -> None:
    assert parse_treatment(_xml(PENSOFT_ID)) == Treatment(
        uuid=PENSOFT_ID,
        master_doc_id='251DCF5BFFD3FF861120C841FFC8FF92',
        doc_version=6,
        update_time='2024-11-30T03:54:49.996Z',
        checkin_user='pensoft',
        doi=PENSOFT_DOI,
        route=PENSOFT,
        approved_facets=())


def test_parse_a_curated_treatment() -> None:
    treatment = parse_treatment(_xml(CURATED_ID))
    assert treatment.uuid == CURATED_ID
    assert treatment.master_doc_id == 'FFDCFFD9FFACE925FF9F63558F378D74'
    assert treatment.doc_version == 7
    assert treatment.update_time == '2025-08-25T20:50:12.152Z'
    assert treatment.checkin_user == 'felipe'
    assert treatment.doi == CURATED_DOI
    assert treatment.route == CURATED
    assert treatment.approved_facets == (
        'bibliography', 'illustrations', 'materialsCitations', 'tables',
        'taxonomicNames', 'treatmentCitations', 'treatments')


@_KEYS
def test_parse_an_identification_key() -> None:
    key = parse_treatment(_xml(KEY_ID))
    assert key.doc_type == 'key'
    assert key.uuid == KEY_ID
    assert key.master_doc_id == '6020FFF7704CFFF7FFF71349FFEDB244'
    assert key.doc_version == 4
    assert key.doi == KEY_DOI
    assert key.route == CURATED


@_KEYS
@pytest.mark.parametrize('uuid', [PENSOFT_ID, CURATED_ID, OTHER_ID])
def test_parse_reports_a_treatment_as_a_treatment(uuid: str) -> None:
    assert parse_treatment(_xml(uuid)).doc_type == 'treatment'


def test_parse_tolerates_missing_optional_attributes() -> None:
    xml = (f'<document docType="treatment" docId="{CURATED_ID}">'
           '<treatment/></document>').encode()
    treatment = parse_treatment(xml)
    assert treatment.uuid == CURATED_ID
    assert (treatment.master_doc_id, treatment.doc_version,
            treatment.update_time, treatment.checkin_user,
            treatment.doi) == (None, None, None, None, None)
    assert treatment.route == PENSOFT


@pytest.mark.parametrize('xml', [
    b'not xml at all',
    b'<html><body>Too many requests</body></html>',
    f'<document docType="figure" docId="{CURATED_ID}"/>'.encode(),
    b'<document docType="treatment"/>',
])
def test_parse_refuses_what_is_not_a_treatment(xml: bytes) -> None:
    with pytest.raises(ValueError):
        parse_treatment(xml)


def test_parse_resolves_no_entities(tmp_path: Path) -> None:
    secret = tmp_path / 'secret.txt'
    secret.write_text('SENTINEL-6617')
    xml = (f'<!DOCTYPE document [<!ENTITY x SYSTEM "file://{secret}">]>'
           f'<document docType="treatment" docId="{CURATED_ID}" '
           'checkinUser="&x;"/>').encode()
    try:
        treatment = parse_treatment(xml)
    except ValueError:
        return
    assert 'SENTINEL' not in (treatment.checkin_user or '')


# --- wanted_treatments -----------------------------------------------------

def test_wanted_groups_ingest_documents_by_treatment() -> None:
    ingest = FakeDatabase('skol_dev')
    ingest.save({'_id': 'crossref-1', 'doi': CURATED_DOI,
                 'plazi': _hit(CURATED_ID)})
    ingest.save({'_id': 'pmc-1',
                 'doi': f'https://doi.org/{CURATED_DOI.upper()}',
                 'plazi': _hit(CURATED_ID)})
    ingest.save({'_id': 'crossref-2', 'doi': PENSOFT_DOI,
                 'plazi': _hit(PENSOFT_ID, OTHER_ID)})
    # Not wanted: no hits, a failed lookup, no stamp, no valid DOI.
    ingest.save({'_id': 'none', 'doi': '10.1080/x',
                 'plazi': {'uuids': [], 'looked_up_at': '2026-12-01'}})
    ingest.save({'_id': 'failed', 'doi': '10.1080/y',
                 'plazi': {'uuids': ['A' * 32], 'failed_at': '2026-12-01'}})
    ingest.save({'_id': 'unstamped', 'doi': '10.1080/z'})
    ingest.save({'_id': 'no-doi', 'plazi': _hit('B' * 32)})
    ingest.save({'_id': '_design/skol', 'views': {}})
    assert wanted_treatments(ingest) == {
        CURATED_ID: Wanted(CURATED_DOI, ['crossref-1', 'pmc-1']),
        PENSOFT_ID: Wanted(PENSOFT_DOI, ['crossref-2']),
        OTHER_ID: Wanted(PENSOFT_DOI, ['crossref-2']),
    }


def test_wanted_skips_ids_that_are_not_treatment_ids() -> None:
    ingest = FakeDatabase('skol_dev')
    ingest.save({'_id': 'a', 'doi': CURATED_DOI,
                 'plazi': _hit(CURATED_ID, '../x', 'short')})
    assert list(wanted_treatments(ingest)) == [CURATED_ID]


# --- needs_fetch -----------------------------------------------------------

def test_needs_fetch() -> None:
    fresh = {'fetched_at': (NOW - timedelta(days=10)).isoformat()}
    old = {'fetched_at': (NOW - timedelta(days=400)).isoformat()}
    error = {'error': 'http_status', 'failed_at': NOW.isoformat()}
    assert needs_fetch(None, NOW)
    assert needs_fetch(error, NOW)
    assert not needs_fetch(fresh, NOW)
    assert not needs_fetch(old, NOW)
    assert needs_fetch(old, NOW, refetch_after_days=365)
    assert not needs_fetch(fresh, NOW, refetch_after_days=365)


# --- fetch_one -------------------------------------------------------------

@_KEYS
def test_fetch_one_stores_the_record_and_the_xml() -> None:
    store = FakeDatabase('skol_plazi_treatments_inbound')
    http = _Http()
    wanted = Wanted(CURATED_DOI, ['crossref-1', 'pmc-1'])
    assert fetch_one(CURATED_ID, wanted, http_client=http, store=store,
                     now=NOW) == 'fetched'
    assert http.requested == [treatment_url(CURATED_ID)]
    record = store[CURATED_ID]
    xml = _xml(CURATED_ID)
    assert {k: v for k, v in record.items()
            if not k.startswith('_')} == {
        'uuid': CURATED_ID,
        'doi': CURATED_DOI,
        'ingest_ids': ['crossref-1', 'pmc-1'],
        'master_doc_id': 'FFDCFFD9FFACE925FF9F63558F378D74',
        'doc_version': 7,
        'update_time': '2025-08-25T20:50:12.152Z',
        'checkin_user': 'felipe',
        'xml_doi': CURATED_DOI,
        'route': CURATED,
        'approved_facets': [
            'bibliography', 'illustrations', 'materialsCitations', 'tables',
            'taxonomicNames', 'treatmentCitations', 'treatments'],
        'doc_type': 'treatment',
        'xml_digest': 'sha256:' + hashlib.sha256(xml).hexdigest(),
        'url': treatment_url(CURATED_ID),
        'fetched_at': NOW.isoformat(),
        'source': RECORD_SOURCE,
    }
    assert _attachment(store, CURATED_ID) == xml
    assert record['_attachments'][XML_ATTACHMENT]['content_type'] == \
        'application/xml'


@_KEYS
def test_fetch_one_stores_a_key() -> None:
    store = FakeDatabase('skol_plazi_treatments_inbound')
    assert fetch_one(KEY_ID, Wanted(KEY_DOI, ['crossref-9']),
                     http_client=_Http(), store=store,
                     now=NOW) == 'fetched'
    record = store[KEY_ID]
    assert record['doc_type'] == 'key'
    assert record['fetched_at'] == NOW.isoformat()
    assert _attachment(store, KEY_ID) == _xml(KEY_ID)


@_KEYS
def test_fetch_one_replaces_an_old_not_treatment_error_on_a_key() -> None:
    store = FakeDatabase('skol_plazi_treatments_inbound')
    store.save({'_id': KEY_ID, 'uuid': KEY_ID, 'doi': KEY_DOI,
                'ingest_ids': ['crossref-9'], 'error': 'not_treatment',
                'detail': "docType is 'key', not a treatment",
                'failed_at': (NOW - timedelta(days=1)).isoformat()})
    assert needs_fetch(store[KEY_ID], NOW)
    assert fetch_one(KEY_ID, Wanted(KEY_DOI, ['crossref-9']),
                     http_client=_Http(), store=store,
                     now=NOW) == 'fetched'
    record = store[KEY_ID]
    assert 'error' not in record and 'detail' not in record
    assert record['doc_type'] == 'key'


@pytest.mark.parametrize('response, reason', [
    (_Response(404), 'http_status'),
    (_Response(200, b'<html>Too many requests</html>'), 'not_treatment'),
    (requests.ConnectionError('down'), 'request_error'),
    # Plazi answered with a different treatment.
    (_Response(200, _xml(PENSOFT_ID)), 'uuid_mismatch'),
])
def test_fetch_one_records_an_error(response: Any, reason: str) -> None:
    store = FakeDatabase('skol_plazi_treatments_inbound')
    http = _Http({CURATED_ID: response})
    wanted = Wanted(CURATED_DOI, ['crossref-1'])
    assert fetch_one(CURATED_ID, wanted, http_client=http, store=store,
                     now=NOW) == 'error'
    record = store[CURATED_ID]
    assert record['error'] == reason
    assert record['failed_at'] == NOW.isoformat()
    assert record['doi'] == CURATED_DOI
    assert record['ingest_ids'] == ['crossref-1']
    assert record['url'] == treatment_url(CURATED_ID)
    assert XML_ATTACHMENT not in record.get('_attachments', {})


def test_a_failed_refetch_keeps_the_good_record() -> None:
    store = FakeDatabase('skol_plazi_treatments_inbound')
    wanted = Wanted(CURATED_DOI, ['crossref-1'])
    fetch_one(CURATED_ID, wanted, http_client=_Http(), store=store,
              now=NOW - timedelta(days=400))
    before = store[CURATED_ID]
    later = NOW
    assert fetch_one(CURATED_ID, wanted,
                     http_client=_Http({CURATED_ID: _Response(503)}),
                     store=store, now=later) == 'error'
    after = store[CURATED_ID]
    assert 'error' not in after
    assert after['last_error'] == {'error': 'http_status', 'detail': '503',
                                   'failed_at': later.isoformat()}
    assert after['fetched_at'] == before['fetched_at']
    assert _attachment(store, CURATED_ID) == \
        _xml(CURATED_ID)


def test_a_successful_fetch_replaces_an_error_record() -> None:
    store = FakeDatabase('skol_plazi_treatments_inbound')
    wanted = Wanted(CURATED_DOI, ['crossref-1'])
    fetch_one(CURATED_ID, wanted,
              http_client=_Http({CURATED_ID: _Response(503)}),
              store=store, now=NOW - timedelta(days=1))
    assert fetch_one(CURATED_ID, wanted, http_client=_Http(), store=store,
                     now=NOW) == 'fetched'
    record = store[CURATED_ID]
    assert 'error' not in record and 'failed_at' not in record
    assert 'last_error' not in record
    assert record['doc_version'] == 7


# --- run -------------------------------------------------------------------

def _ingest() -> FakeDatabase:
    ingest = FakeDatabase('skol_dev')
    ingest.save({'_id': 'a', 'doi': CURATED_DOI, 'plazi': _hit(CURATED_ID)})
    ingest.save({'_id': 'b', 'doi': PENSOFT_DOI,
                 'plazi': _hit(PENSOFT_ID, OTHER_ID)})
    return ingest


def test_run_fetches_each_treatment_once_and_reruns_skip() -> None:
    ingest, store, http = _ingest(), FakeDatabase('inbound'), _Http()
    writes = ingest.writes
    assert run(ingest, store, http, now=NOW) == {
        'wanted': 3, 'fetched': 3, 'skipped': 0, 'error': 0}
    assert sorted(http.requested) == sorted(
        treatment_url(u) for u in (CURATED_ID, PENSOFT_ID, OTHER_ID))
    assert ingest.writes == writes
    again = _Http()
    assert run(ingest, store, again, now=NOW) == {
        'wanted': 3, 'fetched': 0, 'skipped': 3, 'error': 0}
    assert again.requested == []


def test_run_refetches_by_age() -> None:
    ingest, store = _ingest(), FakeDatabase('inbound')
    run(ingest, store, _Http(), now=NOW - timedelta(days=400))
    http = _Http()
    counts = run(ingest, store, http, now=NOW, refetch_after_days=365)
    assert counts['fetched'] == 3 and len(http.requested) == 3


def test_run_counts_errors_and_retries_them() -> None:
    ingest, store = _ingest(), FakeDatabase('inbound')
    counts = run(ingest, store, _Http({OTHER_ID: _Response(500)}), now=NOW)
    assert (counts['fetched'], counts['error']) == (2, 1)
    http = _Http()
    counts = run(ingest, store, http, now=NOW)
    assert (counts['fetched'], counts['skipped'], counts['error']) == (1, 2, 0)
    assert http.requested == [treatment_url(OTHER_ID)]


def test_run_limit_caps_the_fetches() -> None:
    ingest, store, http = _ingest(), FakeDatabase('inbound'), _Http()
    counts = run(ingest, store, http, now=NOW, limit=2)
    assert counts['fetched'] == 2 and len(http.requested) == 2


def test_dry_run_fetches_and_writes_nothing() -> None:
    ingest, store, http = _ingest(), FakeDatabase('inbound'), _Http()
    assert run(ingest, store, http, now=NOW, dry_run=True) == {
        'wanted': 3, 'would_fetch': 3, 'fetched': 0, 'skipped': 0,
        'error': 0}
    assert http.requested == [] and store.writes == 0
