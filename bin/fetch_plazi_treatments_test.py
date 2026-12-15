"""Tests for bin/fetch_plazi_treatments.py (GG-1)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_plazi_treatments  # noqa: E402
from fetch_plazi_treatments import (  # noqa: E402
    DEFAULT_RATE_LIMIT_MAX_MS, DEFAULT_RATE_LIMIT_MIN_MS,
    TREATMENTS_DB_ENV, build_parser, main)
from ingestors.fake_couchdb import FakeServer  # noqa: E402
from ingestors.plazi_treatments import TREATMENTS_DB  # noqa: E402
from ingestors.user_agent import skol_user_agent  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' \
    / 'plazi'
CURATED_ID = '03E587A1FFB1E93AFCAF647B8FFD8B92'
CURATED_DOI = '10.3114/persoonia.2025.54.07'


class _Response:
    def __init__(self, status_code: int, content: bytes = b'') -> None:
        self.status_code = status_code
        self.content = content


class _Http:
    def __init__(self) -> None:
        self.requested: List[str] = []

    def get(self, url: str, **_kwargs: Any) -> _Response:
        self.requested.append(url)
        path = FIXTURES / f"{url.rsplit('/', 1)[-1]}.xml"
        return (_Response(200, path.read_bytes()) if path.exists()
                else _Response(404))


def _server() -> FakeServer:
    server = FakeServer()
    ingest = server.create('skol_dev')
    ingest.save({'_id': 'a', 'doi': CURATED_DOI,
                 'plazi': {'uuids': [CURATED_ID],
                           'looked_up_at': '2026-12-01T00:00:00Z'}})
    return server


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TREATMENTS_DB_ENV, raising=False)


def test_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.rate_limit_min_ms == DEFAULT_RATE_LIMIT_MIN_MS == 1000
    assert args.rate_limit_max_ms == DEFAULT_RATE_LIMIT_MAX_MS == 2000
    assert args.refetch_after_days is None
    assert args.treatments_db is None


def test_main_fetches_into_the_inbound_database(
        capsys: pytest.CaptureFixture[str]) -> None:
    server, http = _server(), _Http()
    assert main(['--ingest-db-name', 'skol_dev'], server=server,
                http_client=http) == 0
    assert CURATED_ID in server[TREATMENTS_DB]
    counts = json.loads(capsys.readouterr().out)
    assert counts['fetched'] == 1 and counts['wanted'] == 1


def test_treatments_db_flag_beats_environment(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TREATMENTS_DB_ENV, 'from_env')
    server = _server()
    main(['--ingest-db-name', 'skol_dev', '--treatments-db', 'from_flag'],
         server=server, http_client=_Http())
    assert 'from_flag' in server and 'from_env' not in server


def test_treatments_db_environment_beats_default(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TREATMENTS_DB_ENV, 'from_env')
    server = _server()
    main(['--ingest-db-name', 'skol_dev'], server=server,
         http_client=_Http())
    assert 'from_env' in server and TREATMENTS_DB not in server


def test_dry_run_creates_nothing_and_fetches_nothing(
        capsys: pytest.CaptureFixture[str]) -> None:
    server, http = _server(), _Http()
    assert main(['--ingest-db-name', 'skol_dev', '--dry-run'],
                server=server, http_client=http) == 0
    assert TREATMENTS_DB not in server and http.requested == []
    assert json.loads(capsys.readouterr().out)['would_fetch'] == 1


def test_limit_and_refetch_are_passed_on(
        monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Dict[str, Any] = {}

    def fake_run(ingest: Any, store: Any, http_client: Any,
                 **kwargs: Any) -> Dict[str, int]:
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(fetch_plazi_treatments, 'run', fake_run)
    main(['--ingest-db-name', 'skol_dev', '--limit', '5',
          '--refetch-after-days', '30'],
         server=_server(), http_client=_Http())
    assert seen['limit'] == 5 and seen['refetch_after_days'] == 30
    assert seen['now'].tzinfo is not None
    assert seen['now'] <= datetime.now(timezone.utc)


@pytest.mark.xfail(strict=True,
                   reason='User-Agent: tests first, not implemented yet')
def test_main_builds_a_polite_rate_limited_client(
        monkeypatch: pytest.MonkeyPatch) -> None:
    made: Dict[str, Any] = {}

    class FakeClient(_Http):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()
            made.update(kwargs)

    monkeypatch.setattr(fetch_plazi_treatments, 'RateLimitedHttpClient',
                        FakeClient)
    main(['--ingest-db-name', 'skol_dev', '--rate-limit-min-ms', '1500'],
         server=_server())
    assert made['user_agent'] == skol_user_agent()
    assert made['rate_limit_min_ms'] == 1500
    assert made['rate_limit_max_ms'] == 2000
