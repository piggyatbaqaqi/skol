"""Tests for bin/ingest.py: the --force option.

Only ``InternetArchiveIngestor`` honours ``force`` so far.  Every other
ingestor would silently swallow it through ``**kwargs``, so ingest.py
refuses it for them instead (Trello #503 is making the flags consistent
across ingestors).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ingest  # noqa: E402
from ingestors.ingestor import Ingestor  # noqa: E402
from ingestors.internet_archive import InternetArchiveIngestor  # noqa: E402

NOT_YET = pytest.mark.xfail(strict=True, reason='--force not added yet')

IA_CONFIG: Dict[str, Any] = {
    'name': 'Sydowia (Internet Archive)', 'journal': 'sydowia',
    'source': 'internet-archive',
    'ingestor_class': 'InternetArchiveIngestor', 'collection': 'pub_sydowia',
}
PENSOFT_CONFIG: Dict[str, Any] = {
    'name': 'MycoKeys', 'source': 'pensoft',
    'ingestor_class': 'PensoftIngestor',
}


class TestSupportsForce:

    def test_ingestors_do_not_by_default(self) -> None:
        assert Ingestor.SUPPORTS_FORCE is False

    @NOT_YET
    def test_internet_archive_does(self) -> None:
        assert InternetArchiveIngestor.SUPPORTS_FORCE is True


class TestParser:

    @NOT_YET
    def test_force_flag(self) -> None:
        args = ingest.create_parser().parse_args(
            ['--publication', 'sydowia-ia', '--force'])
        assert args.force is True

    @NOT_YET
    def test_force_defaults_off(self) -> None:
        args = ingest.create_parser().parse_args(
            ['--publication', 'sydowia-ia'])
        assert args.force is False


class TestCheckForce:

    def test_supported_ingestor_passes(self) -> None:
        ingest.check_force(IA_CONFIG, force=True, skip_existing=False)

    def test_no_force_never_complains(self) -> None:
        ingest.check_force(PENSOFT_CONFIG, force=False, skip_existing=True)

    @NOT_YET
    def test_unsupported_ingestor_is_refused(self) -> None:
        with pytest.raises(ValueError, match='PensoftIngestor'):
            ingest.check_force(PENSOFT_CONFIG, force=True,
                               skip_existing=False)

    @NOT_YET
    def test_force_with_skip_existing_is_refused(self) -> None:
        with pytest.raises(ValueError, match='skip-existing'):
            ingest.check_force(IA_CONFIG, force=True, skip_existing=True)


class FakeIngestor:
    SUPPORTS_FORCE = True
    made: List[Dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        FakeIngestor.made.append(kwargs)

    def ingest(self) -> None:
        pass


def run(config: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    FakeIngestor.made = []
    classes = {**ingest.INGESTOR_CLASSES,
               config['ingestor_class']: FakeIngestor}
    with patch.object(ingest, 'INGESTOR_CLASSES', classes), \
            patch.object(ingest, 'RobotFileParser'):
        ingest.run_ingestion(db=MagicMock(), config=config, verbosity=0,
                             **kwargs)
    return FakeIngestor.made[0]


class TestRunIngestion:

    @NOT_YET
    def test_force_reaches_the_ingestor(self) -> None:
        assert run(IA_CONFIG, force=True)['force'] is True

    def test_no_force_passes_nothing(self) -> None:
        assert 'force' not in run(IA_CONFIG)

    @NOT_YET
    def test_force_is_checked_before_the_ingestor_is_made(self) -> None:
        FakeIngestor.made = []
        with pytest.raises(ValueError):
            with patch.object(ingest, 'RobotFileParser'):
                ingest.run_ingestion(db=MagicMock(), config=PENSOFT_CONFIG,
                                     verbosity=0, force=True)
        assert FakeIngestor.made == []


class TestMain:

    @NOT_YET
    def test_force_with_all_is_refused_before_connecting(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        """--all would reach unsupported ingestors part-way through."""
        with patch.object(sys, 'argv', ['ingest.py', '--all', '--force']), \
                patch.object(ingest.couchdb, 'Server') as server:
            with pytest.raises(SystemExit) as exc:
                ingest.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert 'unrecognized' not in err
        assert '--all' in err
        server.assert_not_called()

    @NOT_YET
    def test_force_on_an_unsupported_publication_is_refused(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        argv = ['ingest.py', '--publication', 'mycokeys', '--force']
        with patch.object(sys, 'argv', argv), \
                patch.object(ingest.couchdb, 'Server') as server:
            with pytest.raises(SystemExit) as exc:
                ingest.main()
        assert exc.value.code == 2
        assert 'PensoftIngestor' in capsys.readouterr().err
        server.assert_not_called()
