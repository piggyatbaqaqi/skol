"""Tests for ingestors/closed_sources.py: the per-database record of
finished closed sources."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.closed_sources import (  # noqa: E402
    CHANGED, DONE, FAILED, PENDING, STATE_DOC_ID, ClosedSourceState,
    entry_hash)
from ingestors.fake_couchdb import FakeDatabase  # noqa: E402

WHEN = datetime(2026, 12, 12, 3, 30, tzinfo=timezone.utc)
LLOYD: Dict[str, Any] = {
    'name': 'Lloyd', 'source': 'bhl', 'ingestor_class': 'BhlIngestor',
    'bibliography_id': '19766', 'closed': True}
SCHWEINITZ: Dict[str, Any] = {
    'name': 'Schweinitz', 'source': 'bhl', 'ingestor_class': 'BhlIngestor',
    'bibliography_id': '146851', 'closed': True}
SOURCES = {'lloyd': LLOYD, 'schweinitz': SCHWEINITZ}


class TestEntryHash:

    def test_independent_of_key_order(self) -> None:
        reordered = dict(reversed(list(LLOYD.items())))
        assert entry_hash(reordered) == entry_hash(LLOYD)

    def test_changes_with_any_value(self) -> None:
        assert entry_hash(dict(LLOYD, bibliography_id='19767')) \
            != entry_hash(LLOYD)

    def test_nested_values_count(self) -> None:
        a = dict(LLOYD, license_assertion={'id': 'public-domain'})
        b = dict(LLOYD, license_assertion={'id': 'CC0-1.0'})
        assert entry_hash(a) != entry_hash(b)

    def test_is_a_string(self) -> None:
        assert isinstance(entry_hash(LLOYD), str)


class TestNewDatabase:

    def test_everything_is_pending(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        assert state.status_of('lloyd', LLOYD) == PENDING
        assert state.pending(SOURCES) == ['lloyd', 'schweinitz']

    def test_reading_writes_nothing(self) -> None:
        db = FakeDatabase('skol_dev')
        ClosedSourceState(db).pending(SOURCES)
        assert db.writes == 0


class TestRecord:

    def test_no_failures_is_done(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        state.record('lloyd', LLOYD, [], WHEN)
        assert state.status_of('lloyd', LLOYD) == DONE
        assert state.pending(SOURCES) == ['schweinitz']

    def test_failures_are_failed_and_still_pending(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        state.record('lloyd', LLOYD,
                     ['BHL item 59615: download failed (ConnectionError)'],
                     WHEN)
        assert state.status_of('lloyd', LLOYD) == FAILED
        assert state.pending(SOURCES) == ['lloyd', 'schweinitz']

    def test_a_later_clean_run_clears_the_failure(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        state.record('lloyd', LLOYD, ['boom'], WHEN)
        state.record('lloyd', LLOYD, [], WHEN)
        assert state.status_of('lloyd', LLOYD) == DONE

    def test_an_edited_entry_is_changed_and_pending(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        state.record('lloyd', LLOYD, [], WHEN)
        edited = dict(LLOYD, rate_limit_min_ms=2000)
        assert state.status_of('lloyd', edited) == CHANGED
        assert state.pending({'lloyd': edited}) == ['lloyd']

    @pytest.mark.xfail(strict=True,
                       reason='ClosedSourceState context not implemented')
    def test_a_changed_context_is_changed_and_pending(self) -> None:
        db = FakeDatabase('skol_dev')
        state = ClosedSourceState(db, context={'license_policy': {'v': 1}})
        state.record('lloyd', LLOYD, [], WHEN)
        later = ClosedSourceState(db, context={'license_policy': {'v': 2}})
        assert later.status_of('lloyd', LLOYD) == CHANGED
        assert later.pending({'lloyd': LLOYD}) == ['lloyd']

    def test_the_same_context_stays_done(self) -> None:
        context = {'license_policy': {'v': 1}}
        state = ClosedSourceState(FakeDatabase('skol_dev'), context=context)
        state.record('lloyd', LLOYD, [], WHEN)
        assert state.status_of('lloyd', LLOYD) == DONE

    def test_pending_keeps_the_order_given(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        assert state.pending({'schweinitz': SCHWEINITZ, 'lloyd': LLOYD}) \
            == ['schweinitz', 'lloyd']


class TestPersistence:

    def test_saved_as_a_local_document(self) -> None:
        db = FakeDatabase('skol_dev')
        state = ClosedSourceState(db)
        state.record('lloyd', LLOYD, [], WHEN)
        state.save()
        assert STATE_DOC_ID == '_local/closed-sources'
        assert STATE_DOC_ID in db

    def test_round_trip(self) -> None:
        db = FakeDatabase('skol_dev')
        state = ClosedSourceState(db)
        state.record('lloyd', LLOYD, [], WHEN)
        state.record('schweinitz', SCHWEINITZ, ['boom'], WHEN)
        state.save()
        again = ClosedSourceState(db)
        assert again.status_of('lloyd', LLOYD) == DONE
        assert again.status_of('schweinitz', SCHWEINITZ) == FAILED

    def test_saves_twice_without_conflict(self) -> None:
        db = FakeDatabase('skol_dev')
        state = ClosedSourceState(db)
        state.record('lloyd', LLOYD, [], WHEN)
        state.save()
        state.record('schweinitz', SCHWEINITZ, [], WHEN)
        state.save()
        assert ClosedSourceState(db).pending(SOURCES) == []

    def test_records_of_other_sources_are_kept(self) -> None:
        # A source no longer closed (or renamed) keeps its record; it is
        # simply not asked about.
        db = FakeDatabase('skol_dev')
        state = ClosedSourceState(db)
        state.record('retired', LLOYD, [], WHEN)
        state.save()
        again = ClosedSourceState(db)
        assert again.pending(SOURCES) == ['lloyd', 'schweinitz']
        assert again.status_of('retired', LLOYD) == DONE


class TestRows:

    def test_one_row_per_source_in_order(self) -> None:
        state = ClosedSourceState(FakeDatabase('skol_dev'))
        state.record('schweinitz', SCHWEINITZ, ['boom'], WHEN)
        rows = state.rows(SOURCES)
        assert [r['key'] for r in rows] == ['lloyd', 'schweinitz']
        assert rows[0] == {'key': 'lloyd', 'status': PENDING,
                           'when': None, 'failures': []}
        assert rows[1] == {'key': 'schweinitz', 'status': FAILED,
                           'when': WHEN.isoformat(), 'failures': ['boom']}
