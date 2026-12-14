"""Tests for ingestors/structure_store.py (E6-1a-4)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.fake_couchdb import FakeDatabase  # noqa: E402
from ingestors.pdf_kind import PdfKind  # noqa: E402
from ingestors.structure_store import (  # noqa: E402

    DOCUMENT_ATTACHMENT,
    DOCUMENTS_DB,
    Action,
    Route,
    kind_of,
    load_document,
    load_raw,
    plan,
    plan_jats,
    raw_attachment,
    route_for,
    save_outcome,
)

# Strict: E6-1b store integration (docs/plans/jats-reader.md §4)
# is not implemented yet; remove once it is.
_XFAIL_STORE_INTEGRATION = pytest.mark.xfail(
    strict=True, reason='E6-1b store integration not yet implemented')


WHEN = '2026-12-11T00:00:00+00:00'
SCAN_KIND = PdfKind(source_kind=SourceKind.SCAN, pages=4, scanned_pages=4,
                    min_ppi=300)
DIGITAL_KIND = PdfKind(source_kind=SourceKind.BORN_DIGITAL, pages=12,
                       scanned_pages=1, min_ppi=150)


def _document(reader_version: str = '1') -> Document:
    return Document(
        doc_id='ing-1',
        blocks=(Block(kind=BlockKind.PARAGRAPH, text='Pileus convex.',
                      source=SourceSpan(pages=(1,)), language='en'),),
        provenance=Provenance(
            source_kind=SourceKind.SCAN, engine='olmocr',
            engine_version='0.4.27', reader='olmocr_reader',
            reader_version=reader_version, recorded_at=WHEN,
            languages=('en',), min_ppi=300, text_layer_discarded=True))


def _save_read(db: FakeDatabase, **overrides: Any) -> None:
    args: Dict[str, Any] = dict(
        ingest_db='skol_dev', pdf_digest='abc', route=Route.OLMOCR,
        recorded_at=WHEN, kind=SCAN_KIND, document=_document(),
        raw=b'{"id": "olmocr record"}')
    args.update(overrides)
    save_outcome(db, 'ing-1', **args)


def _record(**fields: Any) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        '_id': 'ing-1', 'pdf_digest': 'abc', 'route': 'olmocr',
        'provenance': {'reader': 'olmocr_reader', 'reader_version': '1'},
        '_attachments': {DOCUMENT_ATTACHMENT: {}, 'olmocr.json': {}}}
    record.update(fields)
    return record


def test_database_name_follows_the_experiment_convention() -> None:
    # Plan §8.5: experiment 6 gets its own skol_exp_experiment6_* dbs;
    # docs/couchdbs.md: stage-tagged, and structure OCR precedes the
    # annotation stage (01_00).
    assert DOCUMENTS_DB == 'skol_exp_experiment6_00_00_documents'


# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------

def test_route_for() -> None:
    assert route_for(DIGITAL_KIND) is Route.DOCLING
    assert route_for(SCAN_KIND) is Route.OLMOCR
    assert route_for(PdfKind(None, 2, 0, None)) is Route.EMPTY


def test_raw_attachment_names() -> None:
    assert raw_attachment(Route.DOCLING) == 'docling.json'
    assert raw_attachment(Route.OLMOCR) == 'olmocr.json'


@pytest.mark.parametrize('route', [Route.JATS, Route.EMPTY, Route.ERROR])
def test_routes_without_an_engine_have_no_raw_output(route: Route) -> None:
    with pytest.raises(ValueError, match=route.value):
        raw_attachment(route)


# ---------------------------------------------------------------------
# Planning a run
# ---------------------------------------------------------------------

def test_plan_runs_a_new_document() -> None:
    assert plan(None, 'abc', 'olmocr_reader', '1') is Action.RUN


def test_plan_skips_an_unchanged_document() -> None:
    assert plan(_record(), 'abc', 'olmocr_reader', '1') is Action.SKIP


def test_plan_reruns_a_changed_pdf() -> None:
    assert plan(_record(), 'def', 'olmocr_reader', '1') is Action.RUN


def test_plan_rereads_for_a_new_reader_version() -> None:
    assert plan(_record(), 'abc', 'olmocr_reader', '2') is Action.REREAD


def test_plan_runs_when_the_raw_output_is_missing() -> None:
    # Classified but not yet run, or the engine failed last time.
    record = _record(_attachments={}, provenance=None)
    assert plan(record, 'abc', 'olmocr_reader', '1') is Action.RUN
    failed = _record(route='error', _attachments={}, provenance=None,
                     error='olmOCR exited 1')
    assert plan(failed, 'abc', None, None) is Action.RUN


@pytest.mark.parametrize('route', ['jats', 'empty'])
def test_plan_skips_settled_routes_without_a_reader(route: str) -> None:
    record = _record(route=route, _attachments={}, provenance=None)
    assert plan(record, 'abc', None, None) is Action.SKIP
    assert plan(record, 'def', None, None) is Action.RUN


def test_force_always_runs() -> None:
    assert plan(_record(), 'abc', 'olmocr_reader', '1',
                force=True) is Action.RUN


# ---------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------

def test_saved_record_fields() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    _save_read(db)
    record = db['ing-1']
    assert {k: record[k] for k in (
        'ingest_db', 'pdf_digest', 'route', 'recorded_at', 'pages',
        'scanned_pages', 'min_ppi', 'error')} == {
        'ingest_db': 'skol_dev', 'pdf_digest': 'abc', 'route': 'olmocr',
        'recorded_at': WHEN, 'pages': 4, 'scanned_pages': 4,
        'min_ppi': 300, 'error': None}
    # Queryable without opening the attachment.
    assert record['provenance'] == _document().to_dict()['provenance']


def test_saved_attachments_round_trip() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    _save_read(db)
    assert set(db['ing-1']['_attachments']) == {DOCUMENT_ATTACHMENT,
                                                'olmocr.json'}
    assert load_document(db, 'ing-1') == _document()
    assert load_raw(db, 'ing-1') == b'{"id": "olmocr record"}'
    stored = db.get_attachment('ing-1', DOCUMENT_ATTACHMENT)
    assert stored is not None
    assert json.loads(stored.read()) == _document().to_dict()


def test_classified_but_unread_record() -> None:
    # The classification pass records the route before any engine runs.
    db = FakeDatabase(DOCUMENTS_DB)
    save_outcome(db, 'ing-1', ingest_db='skol_dev', pdf_digest='abc',
                 route=Route.DOCLING, recorded_at=WHEN, kind=DIGITAL_KIND)
    record = db['ing-1']
    assert (record['route'], record['provenance']) == ('docling', None)
    assert '_attachments' not in record
    assert load_document(db, 'ing-1') is None
    assert load_raw(db, 'ing-1') is None


def test_jats_record_has_no_classification() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    save_outcome(db, 'ing-1', ingest_db='skol_dev', pdf_digest='abc',
                 route=Route.JATS, recorded_at=WHEN)
    record = db['ing-1']
    assert (record['pages'], record['scanned_pages'],
            record['min_ppi']) == (None, None, None)


def test_error_is_recorded() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    save_outcome(db, 'ing-1', ingest_db='skol_dev', pdf_digest='abc',
                 route=Route.ERROR, recorded_at=WHEN,
                 error='ValueError: not a PDF')
    assert db['ing-1']['error'] == 'ValueError: not a PDF'


def test_saving_again_replaces_record_and_stale_attachments() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    _save_read(db)
    # The PDF changed and now reads as born digital.
    docling_doc = Document.from_dict({
        **_document().to_dict(),
        'provenance': {**_document().to_dict()['provenance'],
                       'source_kind': 'born_digital', 'engine': 'docling',
                       'engine_version': '2.66.0',
                       'reader': 'docling_reader', 'min_ppi': None,
                       'text_layer_discarded': False}})
    _save_read(db, pdf_digest='def', route=Route.DOCLING, kind=DIGITAL_KIND,
               document=docling_doc, raw=b'{"schema_name": "DoclingDocument"}')
    record = db['ing-1']
    assert (record['pdf_digest'], record['route']) == ('def', 'docling')
    assert set(record['_attachments']) == {DOCUMENT_ATTACHMENT,
                                           'docling.json'}
    assert load_document(db, 'ing-1') == docling_doc


def test_an_engine_route_needs_both_document_and_raw() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    with pytest.raises(ValueError, match='raw'):
        _save_read(db, raw=None)
    doc: Optional[Document] = None
    with pytest.raises(ValueError, match='document'):
        _save_read(db, document=doc)


def test_kind_of_reads_back_the_classification() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    _save_read(db)
    assert kind_of(db['ing-1']) == SCAN_KIND
    assert kind_of({'pages': 2, 'scanned_pages': 0, 'min_ppi': None,
                    'source_kind': None}) == PdfKind(None, 2, 0, None)
    assert kind_of({'route': 'jats', 'pages': None}) is None


def test_an_engine_failure_keeps_the_classification() -> None:
    # So the next pass of that engine knows the document is its own.
    db = FakeDatabase(DOCUMENTS_DB)
    save_outcome(db, 'ing-1', ingest_db='skol_dev', pdf_digest='abc',
                 route=Route.OLMOCR, recorded_at=WHEN, kind=SCAN_KIND)
    save_outcome(db, 'ing-1', ingest_db='skol_dev', pdf_digest='abc',
                 route=Route.ERROR, recorded_at=WHEN,
                 error='olmOCR wrote no output')
    record = db['ing-1']
    assert record['route'] == 'error'
    assert kind_of(record) == SCAN_KIND
    assert record['source_kind'] == 'scan'


# ---------------------------------------------------------------------
# JATS records (E6-1b store integration, docs/plans/jats-reader.md §4)
# ---------------------------------------------------------------------

def _jats_document(reader_version: str = '2') -> Document:
    return Document(
        doc_id='ing-1',
        blocks=(Block(kind=BlockKind.PARAGRAPH, text='Pileus convex.',
                      source=SourceSpan(element='/article/body/p[1]'),
                      language='en'),),
        provenance=Provenance(
            source_kind=SourceKind.JATS, engine='taxpub', engine_version='3.0',
            reader='jats', reader_version=reader_version,
            recorded_at=WHEN, languages=('en',)))


def _save_jats(db: FakeDatabase, **overrides: Any) -> None:
    args: Dict[str, Any] = dict(
        ingest_db='skol_dev', pdf_digest=None, xml_digest='x1',
        xml_format='taxpub', route=Route.JATS, recorded_at=WHEN,
        document=_jats_document())
    args.update(overrides)
    save_outcome(db, 'ing-1', **args)


def _jats_record(**fields: Any) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        '_id': 'ing-1', 'pdf_digest': None, 'xml_digest': 'x1',
        'xml_format': 'taxpub', 'route': 'jats',
        'provenance': {'reader': 'jats', 'reader_version': '2'},
        '_attachments': {DOCUMENT_ATTACHMENT: {}}}
    record.update(fields)
    return record


@_XFAIL_STORE_INTEGRATION
def test_plan_jats_runs_a_new_document() -> None:
    assert plan_jats(None, 'x1', 'jats', '2') is Action.RUN


@_XFAIL_STORE_INTEGRATION
def test_plan_jats_skips_an_unchanged_read() -> None:
    assert plan_jats(_jats_record(), 'x1', 'jats', '2') is Action.SKIP


@_XFAIL_STORE_INTEGRATION
def test_plan_jats_runs_a_changed_xml() -> None:
    # Staleness is the XML's digest, not the PDF's (jats-reader.md §2.5).
    assert plan_jats(_jats_record(), 'x2', 'jats', '2') is Action.RUN


@_XFAIL_STORE_INTEGRATION
def test_plan_jats_reads_again_for_a_new_reader_version() -> None:
    # No raw output is stored, so a new reader is a run, not a re-read.
    assert plan_jats(_jats_record(), 'x1', 'jats', '3') is Action.RUN


@_XFAIL_STORE_INTEGRATION
def test_plan_jats_runs_a_classified_or_failed_document() -> None:
    classified = _jats_record(_attachments={}, provenance=None)
    assert plan_jats(classified, 'x1', 'jats', '2') is Action.RUN
    failed = _jats_record(route='error', _attachments={}, provenance=None,
                          error='XMLSyntaxError')
    assert plan_jats(failed, 'x1', 'jats', '2') is Action.RUN


@_XFAIL_STORE_INTEGRATION
def test_plan_jats_force_always_runs() -> None:
    assert plan_jats(_jats_record(), 'x1', 'jats', '2',
                     force=True) is Action.RUN


@_XFAIL_STORE_INTEGRATION
def test_jats_read_is_stored_without_raw_output() -> None:
    # No copy of the XML goes in the store (jats-reader.md §2.5).
    db = FakeDatabase(DOCUMENTS_DB)
    _save_jats(db)
    record = db['ing-1']
    assert set(record['_attachments']) == {DOCUMENT_ATTACHMENT}
    assert load_document(db, 'ing-1') == _jats_document()
    assert load_raw(db, 'ing-1') is None
    assert {k: record[k] for k in (
        'route', 'pdf_digest', 'xml_digest', 'xml_format', 'pages')} == {
        'route': 'jats', 'pdf_digest': None, 'xml_digest': 'x1',
        'xml_format': 'taxpub', 'pages': None}
    assert record['provenance']['reader'] == 'jats'


@_XFAIL_STORE_INTEGRATION
def test_jats_record_keeps_the_pdf_digest_when_there_is_a_pdf() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    _save_jats(db, pdf_digest='abc')
    assert db['ing-1']['pdf_digest'] == 'abc'


@_XFAIL_STORE_INTEGRATION
def test_jats_route_takes_no_raw_output() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    with pytest.raises(ValueError, match='raw'):
        _save_jats(db, raw=b'<article/>')


@_XFAIL_STORE_INTEGRATION
def test_records_without_xml_have_no_xml_fields() -> None:
    db = FakeDatabase(DOCUMENTS_DB)
    _save_read(db)
    assert (db['ing-1']['xml_digest'], db['ing-1']['xml_format']) == (
        None, None)


@_XFAIL_STORE_INTEGRATION
def test_a_jats_failure_keeps_its_xml_fields() -> None:
    # So the next JATS pass knows the failed document is its own.
    db = FakeDatabase(DOCUMENTS_DB)
    save_outcome(db, 'ing-1', ingest_db='skol_dev', pdf_digest=None,
                 xml_digest='x1', xml_format='jats', route=Route.ERROR,
                 recorded_at=WHEN, error='XMLSyntaxError: unclosed tag')
    record = db['ing-1']
    assert (record['route'], record['xml_digest'], record['xml_format']) == (
        'error', 'x1', 'jats')
