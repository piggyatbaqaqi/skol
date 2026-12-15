"""Tests for bin/eval_split_report.py (E6-eval-1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_split import SPLIT_VERSION, Split, split_for  # noqa: E402
from eval_split_report import SHARED_EXAMPLES, main, report  # noqa: E402
from ingestors.fake_couchdb import FakeDatabase, FakeServer  # noqa: E402

# Strict: E6-eval-1 is not implemented yet; remove once it is.
_XFAIL_SPLIT = pytest.mark.xfail(
    strict=True, reason='E6-eval-1 split not yet implemented')

# From eval_split_test.PINNED: one DOI in each split.
TEST_DOI = '10.1016/S0166-0616(14)60231-1'
DEV_DOI = '10.3390/jof11090688'
TRAIN_DOI = '10.3897/mycokeys.1.1'


def _add(db: FakeDatabase, doc_id: str, doi: Optional[str],
         source: Optional[str] = 'crossref',
         journal: Optional[str] = 'Mycologia') -> None:
    doc: Dict[str, Any] = {'_id': doc_id}
    if doi is not None:
        doc['doi'] = doi
    if source is not None:
        doc['source'] = source
    if journal is not None:
        doc['journal'] = journal
    db.save(doc)


def _ingest() -> FakeDatabase:
    db = FakeDatabase('skol_dev')
    _add(db, 'a', TEST_DOI, 'crossref', 'Persoonia')
    # The same article from PMC, written differently: one shared DOI.
    _add(db, 'b', 'https://doi.org/10.1016/s0166-0616%2814%2960231-1',
         'pmc', 'Persoonia')
    _add(db, 'c', DEV_DOI, 'pmc', 'Journal of Fungi')
    _add(db, 'd', TRAIN_DOI, None, 'MycoKeys')
    _add(db, 'e', None, 'bhl', None)
    _add(db, 'f', 'not a doi', 'crossref', 'Mycologia')
    db.save({'_id': '_design/skol', 'views': {}})
    return db


@_XFAIL_SPLIT
def test_fixture_dois_are_in_the_splits_named() -> None:
    # Guards the fixture: if this fails, the pins in eval_split_test.py
    # moved first.
    assert [split_for(d) for d in (TEST_DOI, DEV_DOI, TRAIN_DOI)] == [
        Split.TEST, Split.DEV, Split.TRAIN]


@_XFAIL_SPLIT
def test_report_counts_by_split() -> None:
    result = report(_ingest())
    assert result['split_version'] == SPLIT_VERSION
    assert result['documents'] == 6
    # 'e' has no DOI and 'f' no valid one: both are training.
    assert result['by_split'] == {'test': 2, 'dev': 1, 'train': 3}


@_XFAIL_SPLIT
def test_report_counts_by_source_and_journal() -> None:
    result = report(_ingest())
    assert result['by_source'] == {
        'crossref': {'test': 1, 'train': 1},
        'pmc': {'test': 1, 'dev': 1},
        '?': {'train': 1},
        'bhl': {'train': 1},
    }
    assert result['by_journal'] == {
        'Persoonia': {'test': 2},
        'Journal of Fungi': {'dev': 1},
        'MycoKeys': {'train': 1},
        '?': {'train': 1},
        'Mycologia': {'train': 1},
    }


@_XFAIL_SPLIT
def test_report_counts_documents_without_a_doi() -> None:
    assert report(_ingest())['no_doi'] == {'bhl': 1, 'crossref': 1}


@_XFAIL_SPLIT
def test_report_lists_shared_dois() -> None:
    shared = report(_ingest())['shared_dois']
    assert shared['count'] == 1
    assert shared['documents'] == 2
    assert shared['examples'] == [{
        'doi': '10.1016/s0166-0616(14)60231-1',
        'split': 'test',
        'ingest_ids': ['a', 'b'],
    }]


@_XFAIL_SPLIT
def test_report_lists_only_the_first_shared_dois() -> None:
    db = FakeDatabase('skol_dev')
    for n in range(SHARED_EXAMPLES + 5):
        _add(db, f'x{n}', f'10.9999/skol.{n:03d}')
        _add(db, f'y{n}', f'10.9999/SKOL.{n:03d}')
    shared = report(db)['shared_dois']
    assert shared['count'] == SHARED_EXAMPLES + 5
    assert len(shared['examples']) == SHARED_EXAMPLES
    # In DOI order, so the listing is stable from run to run.
    assert shared['examples'][0]['doi'] == '10.9999/skol.000'


@_XFAIL_SPLIT
def test_report_never_writes_the_ingest_database() -> None:
    db = _ingest()
    before = db.writes
    report(db)
    assert db.writes == before


@_XFAIL_SPLIT
def test_main_prints_the_report(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _ingest()
    assert main(['--ingest-db-name', 'skol_dev'], server=server) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == report(server['skol_dev'])
