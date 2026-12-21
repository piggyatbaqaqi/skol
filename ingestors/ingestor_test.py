"""Tests for ingestors/ingestor.py: the base class's delegation to its
HTTP client, and the dry run of the ingestors that write only through
the base class."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type
from unittest.mock import MagicMock, patch
from uuid import NAMESPACE_URL, uuid5

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.fake_couchdb import FakeDatabase  # noqa: E402
from ingestors.ingenta import IngentaIngestor  # noqa: E402
from ingestors.ingestor import Ingestor  # noqa: E402
from ingestors.local_ingenta import LocalIngentaIngestor  # noqa: E402
from ingestors.local_mykoweb import LocalMykowebJournalsIngestor  # noqa: E402
from ingestors.local_mykoweb_literature import (  # noqa: E402
    LocalMykowebLiteratureIngestor,
)
from ingestors.mdpi import MdpiIngestor  # noqa: E402
from ingestors.medwin_publishers import (  # noqa: E402
    MedwinPublishersIngestor,
)
from ingestors.mycosphere import MycosphereIngestor  # noqa: E402
from ingestors.rate_limited_client import RateLimitedHttpClient  # noqa: E402
from ingestors.taylor_francis import TaylorFrancisIngestor  # noqa: E402

INGESTOR_SOURCE = Path(__file__).resolve().parent / 'ingestor.py'


def _http_client_attributes() -> List[str]:
    """Every ``self.http_client.<name>`` that ingestor.py uses."""
    tree = ast.parse(INGESTOR_SOURCE.read_text())
    names = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == 'http_client'
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == 'self'):
            names.add(node.attr)
    return sorted(names)


def test_finds_the_delegations() -> None:
    # Guards the parametrized test below against vacuously passing.
    assert {'get', 'retry_with_backoff'} <= set(_http_client_attributes())


@pytest.mark.parametrize('name', _http_client_attributes())
def test_every_delegation_names_a_real_client_attribute(name: str) -> None:
    # f6b9b48 (2026-06-24) removed three client methods and left the
    # base class delegating to nothing; this catches the next one.
    client = RateLimitedHttpClient(user_agent='test-agent')
    assert hasattr(client, name)


class _Minimal(Ingestor):
    def ingest(self) -> None:
        pass


def _minimal() -> _Minimal:
    robot_parser = MagicMock()
    robot_parser.can_fetch.return_value = True
    return _Minimal(db=MagicMock(), user_agent='test-agent',
                    robot_parser=robot_parser, verbosity=0)


def test_a_new_ingestor_has_no_failures() -> None:
    # bin/ingest --static counts a source done only when its run ends
    # with no failures, so every ingestor must have the list.
    assert _minimal().failures == []


def test_record_failure_keeps_order() -> None:
    ing = _minimal()
    ing.record_failure('first')
    ing.record_failure('second')
    assert ing.failures == ['first', 'second']


def test_failures_are_per_instance() -> None:
    a, b = _minimal(), _minimal()
    a.record_failure('only a')
    assert b.failures == []


# Trello hHH7ODMS (https://trello.com/c/hHH7ODMS): bin/ingest.py refuses
# --dry-run for an ingestor that does not declare it honours dry_run,
# rather than let **kwargs swallow it and write for real.
def test_ingestors_do_not_support_dry_run_by_default() -> None:
    assert Ingestor.SUPPORTS_DRY_RUN is False


# --- Dry run in the base class (https://trello.com/c/0xyea2yW) --------
#
# Eight ingestors write to CouchDB only through
# Ingestor._ingest_documents(), so one check there gives all of them a
# dry run.  It still fetches feeds, index pages and BibTeX: that is how
# it finds out what a real run would store.

DRY_RUN_XFAIL = pytest.mark.xfail(
    strict=True, reason='https://trello.com/c/0xyea2yW: not implemented')

BASE_WRITERS: List[Type[Ingestor]] = [
    IngentaIngestor, LocalIngentaIngestor, LocalMykowebJournalsIngestor,
    LocalMykowebLiteratureIngestor, MdpiIngestor, MedwinPublishersIngestor,
    MycosphereIngestor, TaylorFrancisIngestor,
]

ARTICLE = 'https://example.org/article/1'
PDF_URL = f'{ARTICLE}.pdf'
PDF_ID = uuid5(NAMESPACE_URL, PDF_URL).hex
PDF_BYTES = b'%PDF-1.4 test'
DOCUMENT = {'url': ARTICLE, 'pdf_url': PDF_URL, 'title': 'Agaricus novus'}


class _PdfUrlIngestor(_Minimal):
    """Takes both URLs straight from the document."""

    def format_pdf_url(self, base: Dict[str, str]) -> str:
        return base['pdf_url']

    def format_human_url(self, base: Dict[str, str]) -> str:
        return base['url']


def _response(content: bytes, status: int = 200) -> MagicMock:
    return MagicMock(status_code=status, content=content)


def _make(cls: Type[Ingestor] = _PdfUrlIngestor,
          db: Optional[FakeDatabase] = None, allowed: bool = True,
          verbosity: int = 0, **kwargs: Any
          ) -> Tuple[Ingestor, FakeDatabase, MagicMock]:
    """An ingestor over an in-memory database and a fake HTTP client
    that serves a PDF for every URL."""
    db = db if db is not None else FakeDatabase('skol_test')
    robot_parser = MagicMock()
    robot_parser.can_fetch.return_value = allowed
    http = MagicMock()
    http.get.return_value = _response(PDF_BYTES)
    ing = cls(db=db, user_agent='test-agent', robot_parser=robot_parser,
              verbosity=verbosity, http_client=http, **kwargs)
    return ing, db, http


def _ingest(ing: Ingestor) -> None:
    ing._ingest_documents([dict(DOCUMENT)], meta={}, bibtex_link=ARTICLE)


def _stored(with_pdf: bool) -> FakeDatabase:
    """A database already holding DOCUMENT."""
    db = FakeDatabase('skol_test')
    doc: Dict[str, Any] = {'_id': PDF_ID, 'pdf_url': PDF_URL}
    db.save(doc)
    if with_pdf:
        db.put_attachment(doc, PDF_BYTES, 'article.pdf', 'application/pdf')
    db.writes = 0
    return db


def _pdf_bytes(db: FakeDatabase) -> Optional[bytes]:
    attachment = db.get_attachment(PDF_ID, 'article.pdf')
    return None if attachment is None else attachment.read()


class TestRealRun:
    """What _ingest_documents() does today, which a dry run must not
    change for anyone else."""

    def test_new_document_is_saved_with_its_pdf(self) -> None:
        ing, db, http = _make()
        _ingest(ing)
        assert db[PDF_ID]['title'] == 'Agaricus novus'
        assert _pdf_bytes(db) == PDF_BYTES
        http.get.assert_called_once()

    def test_missing_pdf_is_added_to_an_existing_document(self) -> None:
        ing, db, _http = _make(db=_stored(with_pdf=False))
        _ingest(ing)
        assert _pdf_bytes(db) == PDF_BYTES

    def test_failed_download_is_recorded_on_the_document(self) -> None:
        ing, db, http = _make()
        http.get.return_value = _response(b'', status=404)
        _ingest(ing)
        assert db[PDF_ID]['download_error'] == 'HTTP 404'
        assert _pdf_bytes(db) is None


class TestDryRunFlag:

    def test_off_by_default(self) -> None:
        assert _make()[0].dry_run is False

    def test_is_kept(self) -> None:
        assert _make(dry_run=True)[0].dry_run is True

    @pytest.mark.parametrize('cls', BASE_WRITERS)
    def test_reaches_each_ingestor(self, cls: Type[Ingestor]) -> None:
        assert _make(cls, dry_run=True)[0].dry_run is True


class TestDryRun:

    @DRY_RUN_XFAIL
    def test_new_document_is_neither_saved_nor_downloaded(self) -> None:
        ing, db, http = _make(dry_run=True)
        _ingest(ing)
        assert db.writes == 0
        http.get.assert_not_called()

    @DRY_RUN_XFAIL
    def test_existing_document_does_not_get_its_missing_pdf(self) -> None:
        ing, db, http = _make(db=_stored(with_pdf=False), dry_run=True)
        _ingest(ing)
        assert db.writes == 0
        http.get.assert_not_called()

    @DRY_RUN_XFAIL
    def test_local_pdf_is_not_stored(self, tmp_path: Path) -> None:
        """A local mirror needs no download, but storing is a write."""
        (tmp_path / '1.pdf').write_bytes(PDF_BYTES)
        ing, db, _http = _make(
            dry_run=True,
            local_pdf_map={'https://example.org/article': str(tmp_path)})
        _ingest(ing)
        assert db.writes == 0

    @DRY_RUN_XFAIL
    def test_reports_a_new_document(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        ing, _db, _http = _make(dry_run=True, verbosity=2)
        _ingest(ing)
        assert (capsys.readouterr().out
                == f'[dry run] {PDF_URL} (new document)\n')

    @DRY_RUN_XFAIL
    def test_reports_a_missing_pdf(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        ing, _db, _http = _make(db=_stored(with_pdf=False), dry_run=True,
                                verbosity=2)
        _ingest(ing)
        assert (capsys.readouterr().out
                == f'[dry run] {PDF_URL} (PDF for existing document)\n')

    @DRY_RUN_XFAIL
    def test_every_document_is_reported(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        """The first one must not end the run."""
        ing, _db, _http = _make(dry_run=True, verbosity=2)
        urls = [f'https://example.org/{n}.pdf' for n in range(3)]
        ing._ingest_documents([{'url': u, 'pdf_url': u} for u in urls],
                              meta={}, bibtex_link=ARTICLE)
        assert capsys.readouterr().out.splitlines() == [
            f'[dry run] {u} (new document)' for u in urls]

    # The next two hold before and after: a real run stores neither, so
    # a dry run must not say it would.
    def test_complete_document_is_not_reported(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        ing, db, _http = _make(db=_stored(with_pdf=True), dry_run=True,
                               verbosity=2)
        _ingest(ing)
        assert '[dry run]' not in capsys.readouterr().out
        assert db.writes == 0

    def test_robots_denial_is_not_reported_as_stored(
            self, capsys: pytest.CaptureFixture[str]) -> None:
        ing, db, _http = _make(allowed=False, dry_run=True, verbosity=2)
        _ingest(ing)
        out = capsys.readouterr().out
        assert '[dry run]' not in out
        assert f'Robot permission denied {PDF_URL}' in out
        assert db.writes == 0


BIBTEX = b"""@article{one,
  title = {Agaricus novus},
  url = {https://example.org/article/1}
}
"""


class TestDryRunByIngestor:
    """The eight ingestors that write only through the base class."""

    @pytest.mark.parametrize('cls', BASE_WRITERS)
    def test_writes_only_through_the_base_class(
            self, cls: Type[Ingestor]) -> None:
        """If one of these gains its own CouchDB access, the base
        class's dry run no longer covers it."""
        path = sys.modules[cls.__module__].__file__
        assert path is not None
        names = {node.attr for node in ast.walk(
                     ast.parse(Path(path).read_text()))
                 if isinstance(node, ast.Attribute)}
        assert not names & {'db', 'save', 'put_attachment'}
        assert cls._ingest_documents is Ingestor._ingest_documents

    @pytest.mark.parametrize('cls', [
        pytest.param(cls, marks=DRY_RUN_XFAIL) for cls in BASE_WRITERS])
    def test_supports_dry_run(self, cls: Type[Ingestor]) -> None:
        assert cls.SUPPORTS_DRY_RUN is True

    @pytest.mark.parametrize('cls', [
        pytest.param(cls, marks=DRY_RUN_XFAIL) for cls in BASE_WRITERS])
    def test_writes_and_downloads_nothing(self, cls: Type[Ingestor]) -> None:
        ing, db, http = _make(cls, dry_run=True)
        _ingest(ing)
        assert db.writes == 0
        http.get.assert_not_called()

    @DRY_RUN_XFAIL
    def test_rss_run_fetches_the_bibtex_but_no_pdf(self) -> None:
        """End to end through ingest(), for the --rss path."""
        ing, db, http = _make(IngentaIngestor, dry_run=True,
                              rss_url='https://example.org/feed')
        http.get.return_value = _response(BIBTEX)
        entry = MagicMock(link=ARTICLE, title='t', summary='s',
                          description='d')
        feed = MagicMock(bozo=False, entries=[entry])
        with patch('ingestors.ingestor.feedparser.parse', return_value=feed):
            ing.ingest()
        assert [call.args[0] for call in http.get.call_args_list] == [
            f'{ARTICLE}?format=bib']
        assert db.writes == 0

    @DRY_RUN_XFAIL
    def test_local_run_writes_nothing(
            self, tmp_path: Path,
            capsys: pytest.CaptureFixture[str]) -> None:
        """End to end through ingest(), for the --local path."""
        (tmp_path / 'art1?format=bib').write_bytes(BIBTEX)
        ing, db, http = _make(LocalIngentaIngestor, dry_run=True,
                              root=tmp_path, verbosity=2)
        ing.ingest()
        assert f'[dry run] {ARTICLE}?crawler=true' in capsys.readouterr().out
        assert db.writes == 0
        http.get.assert_not_called()
