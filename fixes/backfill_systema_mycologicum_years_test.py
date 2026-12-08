"""Tests for fixes/backfill_systema_mycologicum_years.py."""
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

from backfill_systema_mycologicum_years import (  # type: ignore[import]  # noqa: E402,E501
    SYSTEMA_TITLE_ID, VOLUME_YEARS, backfill, main, planned_year,
    systema_docs)

_TODO = pytest.mark.xfail(
    reason='skeleton only; implementation follows (Trello #247)',
    strict=True)


def _doc(item_id: str, **kw: Any) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        '_id': f'doc-{item_id}', 'source': 'bhl',
        'bhl_title_id': '5378', 'bhl_item_id': item_id, 'year': None,
    }
    doc.update(kw)
    return doc


class _Db:
    """Enough of couchdb.Database: find() and save()."""

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = docs
        self.saved: List[Dict[str, Any]] = []
        self.queries: List[Dict[str, Any]] = []

    def find(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.queries.append(query)
        sel = query['selector']
        return [d for d in self.docs
                if all(d.get(k) == v for k, v in sel.items())]

    def save(self, doc: Dict[str, Any]) -> None:
        self.saved.append(dict(doc))


def _three() -> List[Dict[str, Any]]:
    return [_doc('25498'), _doc('25490'), _doc('25330')]


# --- the table -------------------------------------------------------

def test_table_is_the_title_page_years() -> None:
    assert SYSTEMA_TITLE_ID == '5378'
    assert VOLUME_YEARS == {'25498': '1821', '25490': '1822',
                            '25330': '1829'}


# --- planned_year ----------------------------------------------------

@_TODO
@pytest.mark.parametrize('item_id,year', sorted(VOLUME_YEARS.items()))
def test_planned_year_for_each_volume(item_id: str, year: str) -> None:
    assert planned_year(_doc(item_id)) == year


@_TODO
@pytest.mark.parametrize('blank', [None, '', '  '])
def test_blank_year_counts_as_missing(blank: Any) -> None:
    assert planned_year(_doc('25498', year=blank)) == '1821'


@_TODO
def test_missing_year_key_counts_as_missing() -> None:
    doc = _doc('25498')
    del doc['year']
    assert planned_year(doc) == '1821'


@_TODO
def test_year_already_set_needs_nothing() -> None:
    assert planned_year(_doc('25498', year='1821')) is None
    assert planned_year(_doc('25498', year='1999')) is None


@_TODO
def test_other_items_and_sources_need_nothing() -> None:
    assert planned_year(_doc('59705')) is None
    assert planned_year(_doc('25498', source='pmc')) is None


# --- systema_docs ----------------------------------------------------

@_TODO
def test_systema_docs_selects_bhl_title_5378() -> None:
    other = _doc('59705', bhl_title_id='5397')
    db = _Db(_three() + [other])
    found = list(systema_docs(db))
    assert [d['bhl_item_id'] for d in found] == ['25498', '25490', '25330']
    assert db.queries[0]['selector'] == {'source': 'bhl',
                                         'bhl_title_id': '5378'}


@_TODO
def test_systema_docs_asks_for_more_than_the_default_25() -> None:
    db = _Db(_three())
    list(systema_docs(db))
    assert db.queries[0].get('limit', 25) > 25


# --- backfill --------------------------------------------------------

@_TODO
def test_backfill_writes_each_year_with_a_timestamp() -> None:
    db = _Db(_three())
    counts = backfill(db)
    assert {d['bhl_item_id']: d['year'] for d in db.saved} == VOLUME_YEARS
    assert all('modification_time' in d for d in db.saved)
    assert counts == {'scanned': 3, 'written': 3, 'already_set': 0,
                      'conflict': 0}


@_TODO
def test_backfill_dry_run_saves_nothing_but_counts() -> None:
    db = _Db(_three())
    counts = backfill(db, dry_run=True)
    assert db.saved == []
    assert counts['written'] == 3


@_TODO
def test_backfill_is_idempotent() -> None:
    docs = [_doc(i, year=y) for i, y in VOLUME_YEARS.items()]
    db = _Db(docs)
    counts = backfill(db)
    assert db.saved == []
    assert counts == {'scanned': 3, 'written': 0, 'already_set': 3,
                      'conflict': 0}


@_TODO
def test_backfill_reports_a_different_year_and_leaves_it(
        capsys: pytest.CaptureFixture[str]) -> None:
    db = _Db([_doc('25498', year='1820'), _doc('25490'), _doc('25330')])
    counts = backfill(db, verbosity=1)
    assert [d['bhl_item_id'] for d in db.saved] == ['25490', '25330']
    assert counts['conflict'] == 1
    err = capsys.readouterr().err
    assert 'doc-25498' in err and '1820' in err and '1821' in err


@_TODO
def test_backfill_ignores_unknown_items_of_the_title() -> None:
    db = _Db(_three() + [_doc('99999')])
    counts = backfill(db)
    assert counts['scanned'] == 4
    assert counts['written'] == 3


# --- main ------------------------------------------------------------

@_TODO
def test_main_uses_the_ingest_database(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv('INGEST_DB_NAME', 'skol_test')
    db = _Db(_three())
    assert main([], server={'skol_test': db}) == 0
    assert len(db.saved) == 3
    assert 'written: 3' in capsys.readouterr().out


@_TODO
def test_main_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('INGEST_DB_NAME', 'skol_test')
    db = _Db(_three())
    assert main(['--dry-run'], server={'skol_test': db}) == 0
    assert db.saved == []


@_TODO
def test_main_missing_database_is_an_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('INGEST_DB_NAME', 'skol_test')
    assert main([], server={}) == 2


@_TODO
def test_main_rejects_unknown_flags() -> None:
    with pytest.raises(SystemExit):
        main(['--no-such-flag'], server={})
