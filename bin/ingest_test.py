"""Tests for bin/ingest.py: the --force option.

Only ``InternetArchiveIngestor`` honours ``force`` so far.  Every other
ingestor would silently swallow it through ``**kwargs``, so ingest.py
refuses it for them instead (Trello #503 is making the flags consistent
across ingestors).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ingest  # noqa: E402
from ingestors.ingestor import Ingestor  # noqa: E402
from ingestors.internet_archive import InternetArchiveIngestor  # noqa: E402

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

    def test_internet_archive_does(self) -> None:
        assert InternetArchiveIngestor.SUPPORTS_FORCE is True


class TestParser:

    def test_force_flag(self) -> None:
        args = ingest.create_parser().parse_args(
            ['--publication', 'sydowia-ia', '--force'])
        assert args.force is True

    def test_force_defaults_off(self) -> None:
        args = ingest.create_parser().parse_args(
            ['--publication', 'sydowia-ia'])
        assert args.force is False


class TestCheckForce:

    def test_supported_ingestor_passes(self) -> None:
        ingest.check_force(IA_CONFIG, force=True, skip_existing=False)

    def test_no_force_never_complains(self) -> None:
        ingest.check_force(PENSOFT_CONFIG, force=False, skip_existing=True)

    def test_unsupported_ingestor_is_refused(self) -> None:
        with pytest.raises(ValueError, match='PensoftIngestor'):
            ingest.check_force(PENSOFT_CONFIG, force=True,
                               skip_existing=False)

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

    def test_force_reaches_the_ingestor(self) -> None:
        assert run(IA_CONFIG, force=True)['force'] is True

    def test_no_force_passes_nothing(self) -> None:
        assert 'force' not in run(IA_CONFIG)

    def test_force_is_checked_before_the_ingestor_is_made(self) -> None:
        FakeIngestor.made = []
        with pytest.raises(ValueError):
            with patch.object(ingest, 'RobotFileParser'):
                ingest.run_ingestion(db=MagicMock(), config=PENSOFT_CONFIG,
                                     verbosity=0, force=True)
        assert FakeIngestor.made == []


class TestMain:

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


# -- --static: sweep the static sources this database has not finished
# (ingestors/static_sources.py).

from datetime import datetime, timezone  # noqa: E402

from ingestors.static_sources import (  # noqa: E402
    DONE, FAILED, PENDING, StaticSourceState)
from ingestors.fake_couchdb import FakeDatabase  # noqa: E402

WHEN = datetime(2026, 12, 12, 3, 30, tzinfo=timezone.utc)
STATIC: Dict[str, Dict[str, Any]] = {
    'lloyd': {'name': 'Lloyd', 'source': 'bhl',
              'ingestor_class': 'BhlIngestor', 'static': True},
    'schweinitz': {'name': 'Schweinitz', 'source': 'bhl',
                   'ingestor_class': 'BhlIngestor', 'static': True},
    'elenchus': {'name': 'Elenchus', 'source': 'internet-archive',
                 'ingestor_class': 'InternetArchiveIngestor',
                 'static': True},
}


class Runner:
    """Stands in for run_ingestion: per-key failures or exceptions."""

    def __init__(self, outcomes: Optional[Dict[str, Any]] = None) -> None:
        self.outcomes = outcomes or {}
        self.ran: List[str] = []

    def __call__(self, key: str, config: Dict[str, Any]) -> List[str]:
        self.ran.append(key)
        outcome = self.outcomes.get(key, [])
        if isinstance(outcome, BaseException):
            raise outcome
        return list(outcome)


def sweep(db: FakeDatabase, runner: Runner, **kw: Any) -> int:
    return int(ingest.run_static(StaticSourceState(db), STATIC, runner,
                                 verbosity=0, now=lambda: WHEN, **kw))


class TestRunStatic:

    def test_runs_every_pending_source_in_order(self) -> None:
        runner = Runner()
        assert sweep(FakeDatabase('skol_dev'), runner) == 0
        assert runner.ran == ['lloyd', 'schweinitz', 'elenchus']

    def test_clean_runs_are_done_and_saved(self) -> None:
        db = FakeDatabase('skol_dev')
        sweep(db, Runner())
        assert StaticSourceState(db).pending(STATIC) == []

    def test_done_sources_are_not_run_again(self) -> None:
        db = FakeDatabase('skol_dev')
        sweep(db, Runner())
        runner = Runner()
        assert sweep(db, runner) == 0
        assert runner.ran == []

    def test_failures_are_recorded_and_the_sweep_goes_on(self) -> None:
        db = FakeDatabase('skol_dev')
        runner = Runner({'lloyd': ['BHL item 59615: download failed']})
        assert sweep(db, runner) == 1
        assert runner.ran == ['lloyd', 'schweinitz', 'elenchus']
        state = StaticSourceState(db)
        assert state.status_of('lloyd', STATIC['lloyd']) == FAILED
        assert state.status_of('schweinitz', STATIC['schweinitz']) == DONE

    def test_a_failed_source_is_retried_next_time(self) -> None:
        db = FakeDatabase('skol_dev')
        sweep(db, Runner({'lloyd': ['boom']}))
        runner = Runner()
        assert sweep(db, runner) == 0
        assert runner.ran == ['lloyd']

    def test_an_exception_is_a_failure_not_the_end(self) -> None:
        db = FakeDatabase('skol_dev')
        runner = Runner({'schweinitz': RuntimeError('robots.txt 500')})
        assert sweep(db, runner) == 1
        assert runner.ran == ['lloyd', 'schweinitz', 'elenchus']
        row = {r['key']: r for r in StaticSourceState(db).rows(STATIC)}
        assert row['schweinitz']['status'] == FAILED
        assert 'RuntimeError' in row['schweinitz']['failures'][0]

    def test_interrupt_is_not_swallowed_but_earlier_work_is_kept(
            self) -> None:
        db = FakeDatabase('skol_dev')
        runner = Runner({'schweinitz': KeyboardInterrupt()})
        with pytest.raises(KeyboardInterrupt):
            sweep(db, runner)
        state = StaticSourceState(db)
        assert state.status_of('lloyd', STATIC['lloyd']) == DONE
        assert state.status_of('schweinitz', STATIC['schweinitz']) \
            == PENDING

    def test_dry_run_runs_but_records_nothing(self) -> None:
        db = FakeDatabase('skol_dev')
        runner = Runner()
        assert sweep(db, runner, dry_run=True) == 0
        assert runner.ran == ['lloyd', 'schweinitz', 'elenchus']
        assert db.writes == 0


class FailingIngestor(FakeIngestor):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.failures: List[str] = []

    def ingest(self) -> None:
        self.failures.append('BHL item 1: download failed (HTTP 503)')


class TestRunIngestionFailures:

    def test_returns_the_ingestors_failures(self) -> None:
        classes = {**ingest.INGESTOR_CLASSES,
                   IA_CONFIG['ingestor_class']: FailingIngestor}
        with patch.object(ingest, 'INGESTOR_CLASSES', classes), \
                patch.object(ingest, 'RobotFileParser'):
            failures = ingest.run_ingestion(
                db=MagicMock(), config=IA_CONFIG, verbosity=0)
        assert failures == ['BHL item 1: download failed (HTTP 503)']


class TestStaticParser:

    def test_static_flag(self) -> None:
        args = ingest.create_parser().parse_args(['--static'])
        assert args.static is True
        assert args.status is False

    def test_status_flag(self) -> None:
        args = ingest.create_parser().parse_args(['--static', '--status'])
        assert args.status is True

    def test_static_excludes_publication(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            ingest.create_parser().parse_args(
                ['--static', '--publication', 'mycokeys'])
        assert exc.value.code == 2
        assert 'not allowed with argument' in capsys.readouterr().err


class TestStaticMain:

    def _main(self, argv: List[str], db: FakeDatabase,
              failures: Optional[Dict[str, List[str]]] = None) -> Any:
        failures = failures or {}
        server = MagicMock()
        server.__getitem__.side_effect = {'skol_dev': db}.__getitem__
        ran: List[str] = []

        def fake_run(db: Any, config: Dict[str, Any],
                     **kw: Any) -> List[str]:
            ran.append(config['name'])
            return failures.get(config['name'], [])

        with patch.object(sys, 'argv', ['ingest.py', *argv,
                                        '--database', 'skol_dev']), \
                patch.object(ingest.couchdb, 'Server',
                             return_value=server), \
                patch.object(ingest.PublicationRegistry, 'static_sources',
                             return_value=STATIC, create=True), \
                patch.object(ingest, 'run_ingestion', side_effect=fake_run):
            code = ingest.main()
        return code, ran

    def test_clean_sweep_exits_zero(self) -> None:
        code, ran = self._main(['--static'], FakeDatabase('skol_dev'))
        assert code == 0
        assert ran == ['Lloyd', 'Schweinitz', 'Elenchus']

    def test_any_failure_exits_one(self) -> None:
        code, _ran = self._main(['--static'], FakeDatabase('skol_dev'),
                                {'Schweinitz': ['boom']})
        assert code == 1

    def test_status_runs_nothing_and_lists_every_source(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        db = FakeDatabase('skol_dev')
        state = StaticSourceState(db, context=ingest.static_context())
        state.record('lloyd', STATIC['lloyd'], [], WHEN)
        state.record('schweinitz', STATIC['schweinitz'], ['boom'], WHEN)
        state.save()
        code, ran = self._main(['--static', '--status'], db)
        assert code == 0
        assert ran == []
        out = capsys.readouterr().out
        for key, status in [('lloyd', DONE), ('schweinitz', FAILED),
                            ('elenchus', PENDING)]:
            line = next(ln for ln in out.splitlines() if key in ln)
            assert status in line
        assert 'boom' in out

    def test_a_licence_policy_change_reruns_done_sources(self) -> None:
        db = FakeDatabase('skol_dev')
        self._main(['--static'], db)
        _code, ran = self._main(['--static'], db)
        assert ran == []
        with patch.object(ingest, 'static_context',
                          return_value={'license_policy': {'v': 'next'}}):
            _code, ran = self._main(['--static'], db)
        assert ran == ['Lloyd', 'Schweinitz', 'Elenchus']


class TestStaticContext:

    def test_is_the_shipped_licence_policy(self) -> None:
        import json
        from skol_share import share_file
        shipped = json.loads(share_file('approved_licenses.json').read_text())
        assert ingest.static_context() == {'license_policy': shipped}


class TestBlockedPublication:

    def test_blocked_publication_warns_by_name(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        argv = ['ingest.py', '--publication', 'mycology-taylor-francis']
        with patch.object(sys, 'argv', argv), \
                patch.object(ingest.couchdb, 'Server'), \
                patch.object(ingest, 'run_ingestion', return_value=[]):
            code = ingest.main()
        assert code == 0
        assert 'blocked mycology-taylor-francis' in capsys.readouterr().out


# --- --dry-run (Trello hHH7ODMS, https://trello.com/c/hHH7ODMS) -------
#
# Some ingestors ignore ``dry_run``: it reaches them through
# ``**kwargs`` and a "dry run" writes to CouchDB for real.  Like
# --force, ingest.py refuses --dry-run for any ingestor that does not
# declare ``SUPPORTS_DRY_RUN``.

# The ingestors whose dry_run writes nothing (checked by reading each
# one's ingest path, 2026-12-08 and 2026-12-20).
DRY_RUN_SUPPORTED = {
    'AscomyceteOrgIngestor', 'BhlIngestor', 'NaturalisIngestor',
    'OpenLibraryIngestor', 'PmcIngestor',
}
# These write only through the base class, which will honour dry_run
# for all of them (https://trello.com/c/0xyea2yW).
DRY_RUN_IN_BASE = {
    'IngentaIngestor', 'LocalIngentaIngestor',
    'LocalMykowebJournalsIngestor', 'LocalMykowebLiteratureIngestor',
    'MdpiIngestor', 'MedwinPublishersIngestor', 'MycosphereIngestor',
    'TaylorFrancisIngestor',
}
DRY_RUN_UNSUPPORTED = {
    'CrossrefIngestor', 'InternetArchiveIngestor', 'PensoftIngestor',
}
BASE_DRY_RUN_XFAIL = pytest.mark.xfail(
    strict=True, reason='https://trello.com/c/0xyea2yW: not implemented')

BHL_CONFIG: Dict[str, Any] = {
    'name': 'Buller (BHL)', 'source': 'bhl',
    'ingestor_class': 'BhlIngestor',
}


class TestSupportsDryRun:

    def test_every_registered_ingestor_is_classified(self) -> None:
        """A new ingestor must be placed in one list or the other, so
        its dry-run behaviour is decided rather than inherited."""
        assert set(ingest.INGESTOR_CLASSES) == (
            DRY_RUN_SUPPORTED | DRY_RUN_IN_BASE | DRY_RUN_UNSUPPORTED)

    @pytest.mark.parametrize('name', sorted(DRY_RUN_SUPPORTED))
    def test_supported(self, name: str) -> None:
        assert ingest.INGESTOR_CLASSES[name].SUPPORTS_DRY_RUN is True

    @BASE_DRY_RUN_XFAIL
    @pytest.mark.parametrize('name', sorted(DRY_RUN_IN_BASE))
    def test_supported_through_the_base_class(self, name: str) -> None:
        assert ingest.INGESTOR_CLASSES[name].SUPPORTS_DRY_RUN is True

    @pytest.mark.parametrize('name', sorted(DRY_RUN_UNSUPPORTED))
    def test_unsupported(self, name: str) -> None:
        assert ingest.INGESTOR_CLASSES[name].SUPPORTS_DRY_RUN is False


class TestCheckDryRun:

    def test_supported_ingestor_passes(self) -> None:
        ingest.check_dry_run(BHL_CONFIG, dry_run=True)

    def test_no_dry_run_never_complains(self) -> None:
        ingest.check_dry_run(PENSOFT_CONFIG, dry_run=False)

    def test_unsupported_ingestor_is_refused(self) -> None:
        with pytest.raises(ValueError, match='PensoftIngestor'):
            ingest.check_dry_run(PENSOFT_CONFIG, dry_run=True)

    @BASE_DRY_RUN_XFAIL
    def test_mycotaxon_passes(self) -> None:
        """A registry entry that uses IngentaIngestor."""
        config = ingest.PublicationRegistry.get('mycotaxon')
        ingest.check_dry_run(config, dry_run=True)


class DryRunFakeIngestor(FakeIngestor):
    SUPPORTS_DRY_RUN = True


def run_dry(config: Dict[str, Any], fake: type,
            **kwargs: Any) -> List[Dict[str, Any]]:
    """run_ingestion with ``config``'s class replaced by ``fake``;
    returns the constructor arguments of every ingestor made."""
    FakeIngestor.made = []
    classes = {**ingest.INGESTOR_CLASSES, config['ingestor_class']: fake}
    with patch.object(ingest, 'INGESTOR_CLASSES', classes), \
            patch.object(ingest, 'RobotFileParser'):
        ingest.run_ingestion(db=MagicMock(), config=config, verbosity=0,
                             **kwargs)
    return FakeIngestor.made


class NoDryRunFakeIngestor(FakeIngestor):
    SUPPORTS_DRY_RUN = False


class TestRunIngestionDryRun:

    def test_dry_run_reaches_a_supporting_ingestor(self) -> None:
        made = run_dry(BHL_CONFIG, DryRunFakeIngestor, dry_run=True)
        assert made[0]['dry_run'] is True

    def test_refused_before_the_ingestor_is_made(self) -> None:
        FakeIngestor.made = []
        with pytest.raises(ValueError, match='NoDryRunFakeIngestor|'
                           'PensoftIngestor'):
            run_dry(PENSOFT_CONFIG, NoDryRunFakeIngestor, dry_run=True)
        assert FakeIngestor.made == []

    def test_no_dry_run_runs_an_unsupporting_ingestor(self) -> None:
        made = run_dry(PENSOFT_CONFIG, NoDryRunFakeIngestor)
        assert len(made) == 1


def _main_dry_run(argv: List[str], monkeypatch: pytest.MonkeyPatch
                  ) -> MagicMock:
    """Run main() with ``argv``; it must exit 2.  Returns the patched
    couchdb.Server so callers can check nothing connected."""
    monkeypatch.delenv('DRY_RUN', raising=False)
    return _main_refused(argv)


def _main_refused(argv: List[str]) -> MagicMock:
    """main() with ``argv`` must exit 2.  run_ingestion is stubbed so
    that, before the refusal exists, nothing reaches the network."""
    with patch.object(sys, 'argv', ['ingest.py', *argv]), \
            patch.object(ingest.couchdb, 'Server') as server, \
            patch.object(ingest, 'run_ingestion'), \
            patch.object(ingest, 'static_sweep'):
        with pytest.raises(SystemExit) as exc:
            ingest.main()
    assert exc.value.code == 2
    return server


def _main_accepted(argv: List[str], monkeypatch: pytest.MonkeyPatch
                   ) -> Dict[str, Any]:
    """main() with ``argv`` must exit 0 after one run_ingestion call;
    returns that call's keyword arguments."""
    monkeypatch.delenv('DRY_RUN', raising=False)
    with patch.object(sys, 'argv', ['ingest.py', *argv]), \
            patch.object(ingest.couchdb, 'Server'), \
            patch.object(ingest, 'run_ingestion', return_value=[]) as run:
        assert ingest.main() == 0
    run.assert_called_once()
    kwargs: Dict[str, Any] = dict(run.call_args.kwargs)
    return kwargs


class TestMainDryRun:

    def test_unsupported_publication_is_refused_before_connecting(
            self, capsys: pytest.CaptureFixture[str],
            monkeypatch: pytest.MonkeyPatch) -> None:
        server = _main_dry_run(['--publication', 'mycokeys', '--dry-run'],
                               monkeypatch)
        assert 'PensoftIngestor' in capsys.readouterr().err
        server.assert_not_called()

    def test_env_dry_run_is_refused_too(
            self, capsys: pytest.CaptureFixture[str],
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('DRY_RUN', '1')
        server = _main_refused(['--publication', 'mycokeys'])
        assert 'PensoftIngestor' in capsys.readouterr().err
        server.assert_not_called()

    @BASE_DRY_RUN_XFAIL
    def test_rss_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        kwargs = _main_accepted(['--rss', 'https://example.org/feed',
                                 '--source', 'ingenta', '--dry-run'],
                                monkeypatch)
        assert kwargs['config']['ingestor_class'] == 'IngentaIngestor'
        assert kwargs['dry_run'] is True

    @BASE_DRY_RUN_XFAIL
    def test_local_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        kwargs = _main_accepted(['--local', '/nonexistent', '--source',
                                 'ingenta', '--dry-run'], monkeypatch)
        assert kwargs['config']['ingestor_class'] == 'LocalIngentaIngestor'
        assert kwargs['dry_run'] is True

    def test_all_is_refused_before_connecting(
            self, capsys: pytest.CaptureFixture[str],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """--all would reach unsupported ingestors part-way through,
        after real dry runs of the ones before them."""
        server = _main_dry_run(['--all', '--dry-run'], monkeypatch)
        err = capsys.readouterr().err
        assert '--all' in err and '--dry-run' in err
        server.assert_not_called()


_EXAMPLE = re.compile(r'--publication\s+(\S+)[^\n]*--dry-run')


def _dry_run_examples() -> List[str]:
    text = (ingest.__doc__ or '') + (ingest.create_parser().epilog or '')
    return _EXAMPLE.findall(text)


class TestHelpExamples:

    def test_examples_found(self) -> None:
        # Guards the next test against passing vacuously.
        assert _dry_run_examples()

    def test_dry_run_examples_name_a_supporting_ingestor(self) -> None:
        for key in _dry_run_examples():
            config = ingest.PublicationRegistry.get(key)
            assert config is not None, key
            cls = ingest.INGESTOR_CLASSES[config['ingestor_class']]
            assert getattr(cls, 'SUPPORTS_DRY_RUN', False), key
