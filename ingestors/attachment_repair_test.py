"""Tests for ingestors/attachment_repair.py (Trello Y4Anwky7)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from .attachment_repair import (
    CARD, MOVED, REMOVED, REPAIRS_FIELD, apply_repair, format_progress,
    plan_repair, run)
from .crossref_test import ELSEVIER_XML, HTML_SAMPLES, JATS_XML, PDF
from .download_kind_test import HEADLESS_PDF
from .fake_couchdb import FakeDatabase, attachment_digest

NOW = '2026-12-15T22:00:00+00:00'
OTHER_XML = JATS_XML.replace(b'<front/>', b'<front><x/></front>')


def _stub(data: bytes, content_type: str) -> Dict[str, Any]:
    return {'content_type': content_type, 'length': len(data), 'stub': True,
            'digest': attachment_digest(data)}


def _doc(**attachments: bytes) -> Dict[str, Any]:
    """A document with the given attachments (``article_pdf`` names
    ``article.pdf``)."""
    return {'_id': 'doc', '_rev': '1-x', 'journal': 'Mycoscience',
            'issn': ['1340-3540'], 'source': 'crossref',
            '_attachments': {
                name.replace('_', '.'): _stub(data, 'application/pdf'
                                              if name == 'article_pdf'
                                              else 'application/xml')
                for name, data in attachments.items()}}


# ---------------------------------------------------------------- plan

def test_pdf_needs_nothing() -> None:
    assert plan_repair(_doc(article_pdf=PDF), PDF) is None


def test_no_article_pdf_needs_nothing() -> None:
    assert plan_repair(_doc(article_xml=JATS_XML), b'') is None


@pytest.mark.parametrize('name', sorted(HTML_SAMPLES))
def test_html_removed(name: str) -> None:
    html = HTML_SAMPLES[name]
    assert plan_repair(_doc(article_pdf=html), html) == {
        'action': REMOVED, 'kind': 'html', 'to': None}


@pytest.mark.parametrize('content,kind', [
    (b'', 'empty'),
    (b'\x89PNG\r\n\x1a\n', 'unknown'),
    (ELSEVIER_XML, 'elsevier-stub'),
])
def test_other_failed_downloads_removed(content: bytes, kind: str) -> None:
    assert plan_repair(_doc(article_pdf=content), content) == {
        'action': REMOVED, 'kind': kind, 'to': None}


def test_xml_moved_to_article_xml() -> None:
    assert plan_repair(_doc(article_pdf=JATS_XML), JATS_XML) == {
        'action': MOVED, 'kind': 'xml', 'to': 'article.xml'}


def test_xml_identical_to_article_xml_dropped() -> None:
    doc = _doc(article_pdf=JATS_XML, article_xml=JATS_XML)
    assert plan_repair(doc, JATS_XML) == {
        'action': REMOVED, 'kind': 'xml-duplicate', 'to': None}


def test_xml_different_from_article_xml_kept_as_article2() -> None:
    doc = _doc(article_pdf=JATS_XML, article_xml=OTHER_XML)
    assert plan_repair(doc, JATS_XML) == {
        'action': MOVED, 'kind': 'xml', 'to': 'article2.xml'}


def test_next_free_number() -> None:
    doc = _doc(article_pdf=JATS_XML, article_xml=OTHER_XML,
               article2_xml=OTHER_XML + b' ')
    assert plan_repair(doc, JATS_XML)['to'] == 'article3.xml'


def test_xml_identical_to_article2_dropped() -> None:
    doc = _doc(article_pdf=JATS_XML, article_xml=OTHER_XML,
               article2_xml=JATS_XML)
    assert plan_repair(doc, JATS_XML)['kind'] == 'xml-duplicate'


def test_damaged_pdf_kept() -> None:
    """A PDF missing its first bytes is kept for a person to look at."""
    assert plan_repair(_doc(article_pdf=HEADLESS_PDF), HEADLESS_PDF) is None


# --------------------------------------------------------------- apply

def test_apply_records_the_repair() -> None:
    html = HTML_SAMPLES['bot_check']
    doc = _doc(article_pdf=html, article_xml=JATS_XML)
    entry = apply_repair(doc, {'action': REMOVED, 'kind': 'html',
                               'to': None}, NOW)
    assert entry == {'date': NOW, 'card': CARD, 'action': REMOVED,
                     'kind': 'html', 'from': 'article.pdf', 'to': None,
                     'digest': attachment_digest(html),
                     'length': len(html)}
    assert doc[REPAIRS_FIELD] == [entry]
    assert set(doc['_attachments']) == {'article.xml'}


def test_apply_keeps_earlier_repairs() -> None:
    doc = _doc(article_pdf=b'')
    doc[REPAIRS_FIELD] = [{'card': 'earlier'}]
    apply_repair(doc, {'action': REMOVED, 'kind': 'empty', 'to': None},
                 NOW)
    assert [e['card'] for e in doc[REPAIRS_FIELD]] == ['earlier', CARD]


def test_apply_move_names_the_target() -> None:
    doc = _doc(article_pdf=JATS_XML)
    entry = apply_repair(doc, {'action': MOVED, 'kind': 'xml',
                               'to': 'article.xml'}, NOW)
    assert (entry['action'], entry['to']) == (MOVED, 'article.xml')


# ----------------------------------------------------------------- run

def _db(*docs: Dict[str, Any]) -> FakeDatabase:
    """A fake ingest database holding ``docs``; each value is
    {'_id', 'journal', 'issn', 'files': {name: bytes}}."""
    db = FakeDatabase('skol_dev')
    for spec in docs:
        doc = {k: v for k, v in spec.items() if k != 'files'}
        db.save(doc)
        for name, data in spec['files'].items():
            ctype = 'application/pdf' if name.endswith('.pdf') \
                else 'application/xml'
            db.put_attachment(doc, data, name, ctype)
    return db


def _corpus() -> FakeDatabase:
    return _db(
        {'_id': 'good', 'journal': 'J Fungi', 'issn': ['2309-608X'],
         'files': {'article.pdf': PDF}},
        {'_id': 'html', 'journal': 'J Fungi', 'issn': ['2309-608X'],
         'files': {'article.pdf': HTML_SAMPLES['recaptcha']}},
        {'_id': 'stub', 'journal': 'Mycoscience', 'issn': ['1340-3540'],
         'files': {'article.pdf': ELSEVIER_XML}},
        {'_id': 'jats', 'journal': 'Mycologia', 'issn': ['0027-5514'],
         'files': {'article.pdf': JATS_XML}},
        {'_id': 'clash', 'journal': 'Mycologia', 'issn': ['0027-5514'],
         'files': {'article.pdf': JATS_XML, 'article.xml': OTHER_XML}},
        {'_id': 'none', 'journal': 'Mycologia', 'issn': ['0027-5514'],
         'files': {}},
    )


def _attachments(db: FakeDatabase, doc_id: str) -> Dict[str, bytes]:
    doc = db[doc_id]
    out: Dict[str, bytes] = {}
    for name in doc.get('_attachments', {}):
        blob: Optional[Any] = db.get_attachment(doc_id, name)
        assert blob is not None
        out[name] = blob.read()
    return out


def test_dry_run_writes_nothing() -> None:
    db = _corpus()
    before = db.writes
    counts = run(db, write=False, now=NOW)
    assert db.writes == before
    assert counts['write'] is False
    assert counts['checked'] == 6
    assert counts['pdf'] == 1
    assert counts['repaired'] == {'html': 1, 'elsevier-stub': 1, 'xml': 2}
    assert counts['moved_to'] == {'article.xml': 1, 'article2.xml': 1}
    assert counts['by_journal'] == {'J Fungi': 1, 'Mycoscience': 1,
                                    'Mycologia': 2}
    assert counts['reingest'] == ['0027-5514', '1340-3540', '2309-608X']


def test_write_repairs() -> None:
    db = _corpus()
    run(db, write=True, now=NOW)
    assert _attachments(db, 'good') == {'article.pdf': PDF}
    assert _attachments(db, 'html') == {}
    assert _attachments(db, 'stub') == {}
    assert _attachments(db, 'jats') == {'article.xml': JATS_XML}
    assert _attachments(db, 'clash') == {'article.xml': OTHER_XML,
                                         'article2.xml': JATS_XML}
    assert REPAIRS_FIELD not in db['good']
    assert REPAIRS_FIELD not in db['none']
    entry = db['jats'][REPAIRS_FIELD][0]
    assert (entry['action'], entry['to'], entry['card']) == (
        MOVED, 'article.xml', CARD)
    assert db['html']['modification_time']


def test_write_is_idempotent() -> None:
    db = _corpus()
    run(db, write=True, now=NOW)
    before = db.writes
    counts = run(db, write=True, now=NOW)
    assert db.writes == before
    assert counts['repaired'] == {}


def test_interrupted_move_finishes_as_duplicate() -> None:
    """A run stopped after writing article.xml but before dropping
    article.pdf: the next run drops the copy."""
    db = _db({'_id': 'half', 'journal': 'Mycologia', 'issn': ['0027-5514'],
              'files': {'article.pdf': JATS_XML, 'article.xml': JATS_XML}})
    counts = run(db, write=True, now=NOW)
    assert counts['repaired'] == {'xml-duplicate': 1}
    assert _attachments(db, 'half') == {'article.xml': JATS_XML}


def test_doc_ids_restrict() -> None:
    db = _corpus()
    counts = run(db, write=True, now=NOW, doc_ids=['html'])
    assert counts['checked'] == 1
    assert _attachments(db, 'stub') == {'article.pdf': ELSEVIER_XML}


def test_limit_caps_repairs() -> None:
    db = _corpus()
    counts = run(db, write=True, now=NOW, limit=1)
    assert sum(counts['repaired'].values()) == 1


def test_pdf_read_only_in_part() -> None:
    """A real PDF is recognised from its first bytes, not read whole."""
    db = _db({'_id': 'big', 'journal': 'J', 'issn': ['1'],
              'files': {'article.pdf': PDF + b'0' * 10_000_000}})
    reads = []
    original = db.get_attachment

    def spy(doc_id: str, name: str) -> Any:
        blob = original(doc_id, name)
        real_read = blob.read

        def read(n: int = -1) -> bytes:
            data = real_read(n)
            reads.append(len(data))
            return data
        blob.read = read  # type: ignore[method-assign]
        return blob
    db.get_attachment = spy  # type: ignore[method-assign]
    run(db, write=False, now=NOW)
    assert max(reads) <= 65536


def test_damaged_pdfs_reported_not_repaired() -> None:
    db = _db(
        {'_id': 'headless', 'journal': 'FUSE', 'issn': ['2589-3823'],
         'files': {'article.pdf': HEADLESS_PDF}},
        {'_id': 'good', 'journal': 'FUSE', 'issn': ['2589-3823'],
         'files': {'article.pdf': PDF}},
    )
    counts = run(db, write=True, now=NOW)
    assert counts['repaired'] == {}
    assert counts['damaged_pdf'] == ['headless']
    assert counts['reingest'] == []
    assert _attachments(db, 'headless') == {'article.pdf': HEADLESS_PDF}


# ------------------------------------------------------------ progress

PROGRESS_XFAIL = pytest.mark.xfail(strict=True,
                                   reason='repair progress not yet')


@PROGRESS_XFAIL
def test_run_reports_progress_every_n_documents_and_at_the_end() -> None:
    """Each report has the documents checked of the total and the
    counts so far; the last one is the finished run."""
    reports: list = []
    run(_corpus(), write=False, now=NOW, progress=reports.append, every=4)
    assert reports == [
        {'checked': 4, 'total': 6, 'pdf': 1, 'repair': 3, 'damaged': 0},
        {'checked': 6, 'total': 6, 'pdf': 1, 'repair': 4, 'damaged': 0},
    ]


@PROGRESS_XFAIL
def test_run_reports_once_when_every_divides_the_total() -> None:
    reports: list = []
    run(_corpus(), write=False, now=NOW, progress=reports.append, every=3)
    assert [r['checked'] for r in reports] == [3, 6]


def test_progress_does_not_change_the_counts() -> None:
    quiet = run(_corpus(), write=False, now=NOW)
    reported = run(_corpus(), write=False, now=NOW,
                   progress=lambda _p: None, every=1)
    assert quiet == reported


@PROGRESS_XFAIL
def test_format_progress() -> None:
    line = format_progress(
        {'checked': 500, 'total': 2000, 'pdf': 400, 'repair': 90,
         'damaged': 10}, elapsed=20.0)
    assert line == ('checked 500/2000 (25.0%), pdf 400, repair 90, '
                    'damaged 10; 25.0/s, 0:01:00 left')


@PROGRESS_XFAIL
def test_format_progress_before_any_time_has_passed() -> None:
    line = format_progress(
        {'checked': 0, 'total': 10, 'pdf': 0, 'repair': 0, 'damaged': 0},
        elapsed=0.0)
    assert line.endswith('0.0/s, ? left')
