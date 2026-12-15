"""Tests for bin/plazi_coverage_report.py (GG-0)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingestors.fake_couchdb import FakeDatabase, FakeServer, Row  # noqa: E402
from plazi_coverage_report import (  # noqa: E402
    ALL_JOURNALS, OTHER_ROUTE, TAXPUB_ROUTE, decade, doc_state, main,
    report)

pytestmark = pytest.mark.xfail(
    strict=True, raises=NotImplementedError,
    reason='GG-0 coverage report: tests first, not implemented yet')

SOURCE = 'plazi:GgServer:srsStats:v1'
DOI = '10.3897/mycokeys.1.1'


def _hit(*uuids: str) -> Dict[str, Any]:
    return {'uuids': list(uuids), 'looked_up_at': '2026-12-01T00:00:00Z',
            'source': SOURCE}


def _none() -> Dict[str, Any]:
    return {'uuids': [], 'looked_up_at': '2026-12-01T00:00:00Z',
            'source': SOURCE}


# --- doc_state -------------------------------------------------------------

@pytest.mark.parametrize('doc, expected', [
    ({'doi': DOI, 'plazi': _hit('u1')}, 'hit'),
    ({'doi': DOI, 'plazi': _none()}, 'none'),
    ({'doi': DOI, 'plazi': {'failed_at': '2026-12-01T00:00:00Z',
                            'source': SOURCE}}, 'failed'),
    ({'doi': DOI, 'plazi': {'error': 'http_status', 'source': SOURCE}},
     'failed'),
    ({'doi': DOI}, 'not_checked'),
    ({'doi': DOI, 'plazi': {'source': SOURCE}}, 'not_checked'),
    ({'doi': DOI, 'plazi': 'garbage'}, 'not_checked'),
    # A stamp without a valid DOI still counts as no_doi.
    ({'plazi': _hit('u1')}, 'no_doi'),
    ({'doi': 'not a doi', 'plazi': _hit('u1')}, 'no_doi'),
    # DOIs are recognised in any of eval_split's accepted forms.
    ({'doi': 'https://doi.org/10.3897/MycoKeys.1.1', 'plazi': _hit('u1')},
     'hit'),
])
def test_doc_state(doc: Dict[str, Any], expected: str) -> None:
    assert doc_state(doc) == expected


# --- decade ----------------------------------------------------------------

@pytest.mark.parametrize('doc, expected', [
    ({'year': '2019'}, '2010s'),
    ({'year': 2019}, '2010s'),
    ({'year': '1998-2001'}, '1990s'),
    # Documents with no year (Crossref-style records) fall back to
    # publication_date.
    ({'publication_date': '2021-03-04'}, '2020s'),
    ({'year': 'n.d.', 'publication_date': '1975'}, '1970s'),
    ({'year': '1880', 'publication_date': '2021-03-04'}, '1880s'),
    ({'year': None}, '?'),
    ({}, '?'),
])
def test_decade(doc: Dict[str, Any], expected: str) -> None:
    assert decade(doc) == expected


# --- report ----------------------------------------------------------------

def _ingest(db: Optional[FakeDatabase] = None) -> FakeDatabase:
    if db is None:
        db = FakeDatabase('skol_dev')
    db.save({'_id': 'a', 'doi': DOI, 'journal': 'MycoKeys',
             'year': '2015', 'xml_format': 'taxpub',
             'plazi': _hit('u1', 'u2', 'u3')})
    db.save({'_id': 'b', 'doi': '10.3767/x', 'journal': 'Persoonia',
             'year': '2025', 'plazi': _hit('u4')})
    db.save({'_id': 'c', 'doi': '10.1080/y', 'journal': 'Mycologia',
             'year': '1950', 'plazi': _none()})
    db.save({'_id': 'd', 'doi': '10.1080/z', 'journal': 'Mycologia',
             'plazi': {'failed_at': '2026-12-01T00:00:00Z'}})
    db.save({'_id': 'e', 'doi': '10.5248/w', 'year': '2001'})
    db.save({'_id': 'f', 'journal': 'Mycotaxon', 'year': '1975'})
    db.save({'_id': '_design/skol', 'views': {}})
    return db


def test_report_counts_states() -> None:
    result = report(_ingest())
    assert result['database'] == 'skol_dev'
    assert result['documents'] == 6
    assert result['total'] == {'hit': 2, 'none': 1, 'failed': 1,
                               'not_checked': 1, 'no_doi': 1}


def test_report_breaks_down_by_journal_decade_and_route() -> None:
    result = report(_ingest())
    assert result['by_journal'] == {
        'MycoKeys': {'hit': 1},
        'Persoonia': {'hit': 1},
        'Mycologia': {'none': 1, 'failed': 1},
        '?': {'not_checked': 1},
        'Mycotaxon': {'no_doi': 1},
    }
    assert result['by_decade'] == {
        '1950s': {'none': 1}, '1970s': {'no_doi': 1},
        '2000s': {'not_checked': 1}, '2010s': {'hit': 1},
        '2020s': {'hit': 1}, '?': {'failed': 1},
    }
    assert list(result['by_decade']) == sorted(result['by_decade'])
    assert result['by_proxy_route'] == {
        TAXPUB_ROUTE: {'hit': 1},
        OTHER_ROUTE: {'hit': 1, 'none': 1, 'failed': 1,
                      'not_checked': 1, 'no_doi': 1},
    }


def test_report_counts_treatments_of_hits_only() -> None:
    db = _ingest()
    # Stale uuids on a failed lookup are not counted.
    db.save({'_id': 'g', 'doi': '10.1/q', 'journal': 'MycoKeys',
             'plazi': {'uuids': ['u9'], 'failed_at': '2026-12-01'}})
    result = report(db)
    assert result['plazi_uuids'] == {'MycoKeys': 3, 'Persoonia': 1,
                                     ALL_JOURNALS: 4}


def test_report_counts_stamp_sources() -> None:
    result = report(_ingest())
    # a, b and c carry SOURCE; d's stamp has none; e and f have no stamp.
    assert result['stamp_sources'] == {SOURCE: 3, '?': 1}


def test_report_is_read_only() -> None:
    db = _ingest()
    before = db.writes
    report(db)
    assert db.writes == before


class _PagingDatabase(FakeDatabase):
    """Honours _all_docs ``limit`` and ``startkey``, and records the
    requests."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.requests: List[Dict[str, Any]] = []

    def view(self, name: str, include_docs: bool = False,
             **options: Any) -> List[Row]:
        self.requests.append(dict(options))
        rows = super().view(name, include_docs=include_docs)
        start: Optional[str] = options.get('startkey')
        if start is not None:
            rows = [r for r in rows if r.id >= start]
        limit = options.get('limit')
        return rows if limit is None else rows[:limit]


def test_report_pages_through_all_documents_once() -> None:
    db = _PagingDatabase('skol_dev')
    for i in range(7):
        db.save({'_id': f'doc{i}', 'doi': f'10.1/{i}', 'plazi': _none()})
    result = report(db, page_size=3)
    assert result['documents'] == 7
    assert result['total'] == {'none': 7}
    assert all(r.get('limit') is not None for r in db.requests)
    assert len(db.requests) == 3


# --- main ------------------------------------------------------------------

def test_main_prints_the_report_for_the_named_database(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = FakeServer()
    db = _ingest(server.create('skol_other'))
    assert main(['--ingest-db-name', 'skol_other'], server=server) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == report(db)
    assert printed['database'] == 'skol_other'
