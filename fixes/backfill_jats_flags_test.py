"""Tests for fixes/backfill_jats_flags.py.

The census that motivated re-detection (production skol_dev,
2026-12-04, 15 244 documents with an article.xml):

* 1 274 have a TaxPub header; 1 062 of them are stored as
  ``xml_format: jats`` and 150 of those carry ``is_taxpub: false``;
* 220 declare plain JATS, carry taxon-treatment markup, and carry
  ``is_taxpub: false``;
* 1 061 are Internet Archive DjVuXML with no format fields at all,
  every one with an ``xml_url`` ending ``_djvu.xml``;
* 91 have an article.xml but no ``xml_available``;
* 1 is an XHTML landing page.

The old script trusted the stored ``xml_format`` and skipped documents
without one, so it could fix none of these but the 220.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backfill_jats_flags import (  # noqa: E402
    BackfillCounts,
    backfill_db,
    format_fields,
)

NOT_YET = pytest.mark.xfail(strict=True, reason='re-detection not written')

TAXPUB_XML = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<!DOCTYPE article PUBLIC "-//TaxPub//DTD Taxonomic Treatment '
    b'Publishing DTD v1.0 20180101//EN" "tax-treatment-NS0-v1.dtd">\n'
    b'<article xmlns:tp="http://www.plazi.org/taxpub">\n'
    b'<body><tp:taxon-treatment/></body></article>'
)
JATS_XML = (
    b'<?xml version="1.0"?>\n<!DOCTYPE article PUBLIC '
    b'"-//NLM//DTD JATS v1.2//EN">\n<article><body>text</body></article>'
)
JATS_WITH_TREATMENTS_XML = (
    b'<?xml version="1.0"?>\n<!DOCTYPE article PUBLIC '
    b'"-//NLM//DTD JATS v1.2//EN">\n<article><body>'
    + b'x' * 5000
    + b'<sec sec-type="taxon-treatment"><title>Taxonomy</title></sec>'
    b'</body></article>'
)
DJVU_URL = 'https://archive.org/download/jstor-3752310/3752310_djvu.xml'
XHTML = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html PUBLIC '
    b'"-//W3C//DTD XHTML 1.0 Strict//EN">\n<html><body>Sign in</body>'
)

CORRECT_JATS = {'xml_format': 'jats', 'is_jats': True, 'is_taxpub': False,
                'xml_available': True}
CORRECT_TAXPUB = {'xml_format': 'taxpub', 'is_jats': True,
                  'is_taxpub': True, 'xml_available': True}


def doc(**fields: Any) -> Dict[str, Any]:
    return {'_id': 'd', '_attachments': {'article.xml': {}}, **fields}


# ---------------------------------------------------------------------
# format_fields: what a document should change
# ---------------------------------------------------------------------

class TestFormatFields:

    @NOT_YET
    def test_taxpub_stored_as_jats_becomes_taxpub(self) -> None:
        stored = doc(xml_format='jats', is_jats=True, is_taxpub=True,
                     xml_available=True)
        assert format_fields(stored, TAXPUB_XML) == {'xml_format': 'taxpub'}

    @NOT_YET
    def test_taxpub_stored_as_jats_not_taxpub_gets_both_fixed(self) -> None:
        stored = doc(xml_format='jats', is_jats=True, is_taxpub=False)
        assert format_fields(stored, TAXPUB_XML) == {
            'xml_format': 'taxpub', 'is_taxpub': True,
            'xml_available': True}

    @NOT_YET
    def test_jats_with_treatment_markup_becomes_is_taxpub(self) -> None:
        stored = doc(**{**CORRECT_JATS})
        assert format_fields(stored, JATS_WITH_TREATMENTS_XML) == {
            'is_taxpub': True}

    @NOT_YET
    def test_djvu_is_known_from_xml_url_without_content(self) -> None:
        assert format_fields(doc(xml_url=DJVU_URL), None) == {
            'xml_format': 'djvu', 'is_jats': False, 'is_taxpub': False,
            'xml_available': True}

    @NOT_YET
    def test_djvu_content_is_never_read(self) -> None:
        """Even content that looks like TaxPub: the source decides."""
        assert format_fields(doc(xml_url=DJVU_URL), TAXPUB_XML)[
            'xml_format'] == 'djvu'

    def test_other_documents_need_content(self) -> None:
        """No content and no telling source: nothing to write."""
        assert format_fields(doc(), None) == {}

    def test_correct_plain_jats_is_unchanged(self) -> None:
        assert format_fields(doc(**CORRECT_JATS), JATS_XML) == {}

    def test_correct_taxpub_is_unchanged(self) -> None:
        assert format_fields(doc(**CORRECT_TAXPUB), TAXPUB_XML) == {}

    def test_unrecognised_content_is_unchanged(self) -> None:
        """An XHTML landing page: no format to write, and the stored
        fields are left as they are rather than guessed at."""
        assert format_fields(doc(), XHTML) == {}

    def test_stored_fields_are_not_returned_unless_changed(self) -> None:
        stored = doc(xml_format='jats', is_jats=True, is_taxpub=True,
                     xml_available=True)
        assert 'is_jats' not in format_fields(stored, TAXPUB_XML)


# ---------------------------------------------------------------------
# backfill_db: the pass over a database
# ---------------------------------------------------------------------

class FakeAttachment(io.BytesIO):
    pass


class FakeDb:
    """The slice of couchdb.Database the backfill uses."""

    def __init__(self, docs: List[Dict[str, Any]],
                 attachments: Dict[str, bytes],
                 fail_saves: bool = False) -> None:
        self.docs = {d['_id']: dict(d) for d in docs}
        self.attachments = attachments
        self.fail_saves = fail_saves
        self.saved: List[Dict[str, Any]] = []
        self.fetched: List[str] = []

    def __iter__(self) -> Iterator[str]:
        return iter(list(self.docs))

    def __getitem__(self, doc_id: str) -> Dict[str, Any]:
        return dict(self.docs[doc_id])

    def get_attachment(self, doc_id: str,
                       name: str) -> Optional[FakeAttachment]:
        self.fetched.append(doc_id)
        content = self.attachments.get(doc_id)
        return None if content is None else FakeAttachment(content)

    def save(self, document: Dict[str, Any]) -> None:
        if self.fail_saves:
            raise RuntimeError('conflict')
        self.saved.append(dict(document))
        self.docs[document['_id']] = dict(document)


def corpus() -> FakeDb:
    return FakeDb(
        docs=[
            {'_id': 'taxpub', '_attachments': {'article.xml': {}},
             'xml_format': 'jats', 'is_jats': True, 'is_taxpub': False,
             'title': 'kept'},
            {'_id': 'djvu', '_attachments': {'article.xml': {}},
             'xml_url': DJVU_URL},
            {'_id': 'jats', '_attachments': {'article.xml': {}},
             **CORRECT_JATS},
            {'_id': 'page', '_attachments': {'article.xml': {}}},
            {'_id': 'pdf-only', '_attachments': {'article.pdf': {}}},
        ],
        attachments={'taxpub': TAXPUB_XML, 'djvu': b'<DjVuXML/>',
                     'jats': JATS_XML, 'page': XHTML},
    )


def quiet(db: FakeDb, dry_run: bool) -> BackfillCounts:
    return backfill_db(db, dry_run=dry_run, verbosity=0)


class TestBackfillDb:

    @NOT_YET
    def test_documents_without_a_stored_format_are_processed(self) -> None:
        db = corpus()
        quiet(db, dry_run=False)
        assert db.docs['djvu']['xml_format'] == 'djvu'

    @NOT_YET
    def test_saved_documents_keep_their_other_fields(self) -> None:
        db = corpus()
        quiet(db, dry_run=False)
        assert db.docs['taxpub']['xml_format'] == 'taxpub'
        assert db.docs['taxpub']['is_taxpub'] is True
        assert db.docs['taxpub']['title'] == 'kept'

    @NOT_YET
    def test_counts(self) -> None:
        counts = quiet(corpus(), dry_run=False)
        assert counts == BackfillCounts(updated=2, unchanged=1, no_xml=1,
                                        errors=0, unrecognised=['page'])

    @NOT_YET
    def test_dry_run_counts_but_saves_nothing(self) -> None:
        db = corpus()
        counts = quiet(db, dry_run=True)
        assert counts.updated == 2
        assert db.saved == []

    @NOT_YET
    def test_a_second_pass_changes_nothing(self) -> None:
        db = corpus()
        quiet(db, dry_run=False)
        counts = quiet(db, dry_run=False)
        assert counts.updated == 0
        assert counts.unchanged == 3

    def test_documents_without_article_xml_are_not_fetched(self) -> None:
        db = corpus()
        quiet(db, dry_run=True)
        assert 'pdf-only' not in db.fetched

    def test_djvu_documents_are_not_fetched(self) -> None:
        db = corpus()
        quiet(db, dry_run=True)
        assert 'djvu' not in db.fetched

    @NOT_YET
    def test_a_failed_save_is_counted_not_raised(self) -> None:
        db = corpus()
        db.fail_saves = True
        counts = quiet(db, dry_run=False)
        assert counts.errors == 2
        assert counts.updated == 0
