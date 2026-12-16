"""Tests for bin/repair_attachments.py (Trello Y4Anwky7)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import repair_attachments  # noqa: E402
from ingestors.crossref_test import HTML_SAMPLES  # noqa: E402
from ingestors.fake_couchdb import FakeServer  # noqa: E402


def _server() -> FakeServer:
    server = FakeServer()
    db = server.create('skol_dev')
    doc = {'_id': 'html', 'journal': 'J Fungi', 'issn': ['2309-608X']}
    db.save(doc)
    db.put_attachment(doc, HTML_SAMPLES['bot_check'], 'article.pdf',
                      'application/pdf')
    return server


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('DRY_RUN', 'LIMIT', 'DOC_IDS', 'INGEST_DB_NAME',
                 'VERBOSITY'):
        monkeypatch.delenv(name, raising=False)


def test_default_is_a_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    before = server['skol_dev'].writes
    assert repair_attachments.main(['--ingest-db-name', 'skol_dev'],
                                   server=server) == 0
    assert server['skol_dev'].writes == before
    out = json.loads(capsys.readouterr().out)
    assert out['ingest_db'] == 'skol_dev'
    assert out['write'] is False
    assert out['repaired'] == {'html': 1}


def test_write(capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    repair_attachments.main(['--ingest-db-name', 'skol_dev', '--write'],
                            server=server)
    assert 'article.pdf' not in server['skol_dev']['html'].get(
        '_attachments', {})
    assert json.loads(capsys.readouterr().out)['write'] is True


def test_write_and_dry_run_contradict() -> None:
    with pytest.raises(SystemExit):
        repair_attachments.main(['--ingest-db-name', 'skol_dev', '--write',
                                 '--dry-run'], server=_server())


@pytest.mark.xfail(strict=True, reason='repair progress not yet')
def test_verbosity_3_reports_progress_on_stderr(
        capsys: pytest.CaptureFixture[str]) -> None:
    """Progress goes to stderr, so stdout stays the one JSON report."""
    assert repair_attachments.main(
        ['--ingest-db-name', 'skol_dev', '--verbosity', '3'],
        server=_server()) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)['repaired'] == {'html': 1}
    assert 'checked 1/1 (100.0%)' in captured.err


def test_lower_verbosity_reports_no_progress(
        capsys: pytest.CaptureFixture[str]) -> None:
    repair_attachments.main(['--ingest-db-name', 'skol_dev',
                             '--verbosity', '2'], server=_server())
    assert 'checked' not in capsys.readouterr().err
