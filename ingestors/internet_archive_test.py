"""Tests for ingestors/internet_archive.py (Trello #502).

The first classes pin what the ingestor already does.  The rest is new:

* ``TestFormatFields``: an item's ``<item>_djvu.xml`` is the OCR text
  layer of a scan, and the document should say so (``xml_format: djvu``)
  instead of carrying no format fields at all, as 1 061 production
  documents did until ``fixes/backfill_jats_flags.py`` labelled them on
  2026-12-04.
* ``TestProvenance``: ``journal`` and ``source``.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import (
    AbstractSet, Any, Dict, Iterator, List, Optional, Tuple,
)
from unittest.mock import MagicMock, patch

import pytest

from .internet_archive import InternetArchiveIngestor

IDENT = 'jstor-3752310'
PDF = '3752310.pdf'
DJVU = '3752310_djvu.xml'
PDF_URL = f'https://archive.org/download/{IDENT}/{PDF}'
XML_URL = f'https://archive.org/download/{IDENT}/{DJVU}'
PDF_BYTES = b'%PDF-1.4 scan'
DJVU_BYTES = (b'<?xml version="1.0" encoding="UTF-8"?>\n'
              b'<!DOCTYPE DjVuXML>\n<DjVuXML><BODY/></DjVuXML>')
METADATA = {
    'title': 'New Species of Fungi',
    'volume': 5,
    'issue': 2,
    'date': '1889-06',
    'issn': '10520368',
    'publisher': 'The Journal of Mycology',
}
FORMAT_FIELDS = ('xml_format', 'is_jats', 'is_taxpub', 'xml_available')


# ---------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------

class Conflict(Exception):
    """Stands in for couchdb.http.ResourceConflict."""


class FakeDb:
    """The slice of couchdb.Database the ingestor uses, with revisions:
    a write that carries a stale ``_rev`` raises, as CouchDB does."""

    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}
        self.attachments: Dict[Tuple[str, str], bytes] = {}
        self.saves = 0

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self.docs

    def __getitem__(self, doc_id: str) -> Dict[str, Any]:
        return copy.deepcopy(self.docs[doc_id])

    def _bump(self, doc: Dict[str, Any]) -> str:
        doc_id = doc['_id']
        stored = self.docs.get(doc_id)
        if stored is not None and doc.get('_rev') != stored['_rev']:
            raise Conflict(doc_id)
        n = int(stored['_rev'].split('-')[0]) + 1 if stored else 1
        rev = f'{n}-x'
        doc['_rev'] = rev
        return rev

    def save(self, doc: Dict[str, Any]) -> Tuple[str, str]:
        stored = self.docs.get(doc['_id'])
        attachments = (stored or {}).get('_attachments')
        rev = self._bump(doc)
        record = copy.deepcopy(doc)
        if attachments is not None:
            record['_attachments'] = attachments
        self.docs[doc['_id']] = record
        self.saves += 1
        return doc['_id'], rev

    def put_attachment(self, doc: Dict[str, Any], content: Any,
                       filename: str, content_type: str) -> None:
        rev = self._bump(doc)
        data = content.read()
        self.attachments[(doc['_id'], filename)] = data
        stored = self.docs[doc['_id']]
        stored['_rev'] = rev
        stored.setdefault('_attachments', {})[filename] = {
            'content_type': content_type, 'length': len(data),
            'stub': True}

    def seed(self, doc: Dict[str, Any], attachments: List[str]) -> None:
        record = copy.deepcopy(doc)
        record['_rev'] = '1-x'
        record['_attachments'] = {name: {'stub': True}
                                  for name in attachments}
        self.docs[doc['_id']] = record


class FakeItem:
    """An internetarchive Item: metadata, a file list, and download()."""

    def __init__(self, files: Dict[str, bytes],
                 metadata: Optional[Dict[str, Any]] = None,
                 failing: AbstractSet[str] = frozenset(),
                 vanishing: AbstractSet[str] = frozenset()) -> None:
        self.metadata = dict(METADATA if metadata is None else metadata)
        self.files = [{'name': name, 'size': str(len(data))}
                      for name, data in files.items()]
        self._content = files
        self.failing = failing
        self.vanishing = vanishing
        self.downloaded: List[str] = []

    def download(self, files: List[str], destdir: str, verbose: bool,
                 no_directory: bool) -> None:
        for name in files:
            self.downloaded.append(name)
            if name in self.failing:
                raise OSError(f'download of {name} failed')
            if name in self.vanishing:
                continue
            (Path(destdir) / name).write_bytes(self._content[name])


def make_ingestor(db: FakeDb, **kwargs: Any) -> InternetArchiveIngestor:
    return InternetArchiveIngestor(
        db=db, user_agent='test', robot_parser=MagicMock(), verbosity=0,
        collection='jstor_jmycology', **kwargs)


def ingest_item(item: FakeItem, db: Optional[FakeDb] = None,
                **kwargs: Any) -> Tuple[FakeDb, Optional[Dict[str, Any]]]:
    db = FakeDb() if db is None else db
    with patch('ingestors.internet_archive.ia.get_item',
               return_value=item):
        make_ingestor(db, **kwargs)._ingest_item(IDENT)
    docs = list(db.docs.values())
    return db, (docs[0] if docs else None)


def scan() -> FakeItem:
    return FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES})


# ---------------------------------------------------------------------
# What the ingestor does today
# ---------------------------------------------------------------------

class TestNewItem:

    def test_metadata(self) -> None:
        _db, doc = ingest_item(scan())
        assert doc is not None
        assert doc['title'] == 'New Species of Fungi'
        assert doc['itemtype'] == 'article'
        assert doc['url'] == f'https://archive.org/details/{IDENT}'
        assert doc['human_url'] == doc['url']
        assert doc['pdf_url'] == PDF_URL
        assert doc['xml_url'] == XML_URL
        assert doc['identifier'] == IDENT
        assert doc['volume'] == '5'
        assert doc['number'] == '2'
        assert doc['publication_date'] == '1889-06-01'
        assert doc['year'] == '1889'
        assert doc['issn'] == '10520368'
        assert doc['publisher'] == 'The Journal of Mycology'
        assert 'create_time' in doc

    def test_id_is_derived_from_the_pdf_url(self) -> None:
        from uuid import NAMESPACE_URL, uuid5
        _db, doc = ingest_item(scan())
        assert doc is not None
        assert doc['_id'] == uuid5(NAMESPACE_URL, PDF_URL).hex

    def test_attaches_pdf_and_xml(self) -> None:
        db, doc = ingest_item(scan())
        assert doc is not None
        assert db.attachments[(doc['_id'], 'article.pdf')] == PDF_BYTES
        assert db.attachments[(doc['_id'], 'article.xml')] == DJVU_BYTES

    def test_derivative_pdfs_are_not_the_article(self) -> None:
        item = FakeItem({'x_bw.pdf': b'bw', PDF: PDF_BYTES,
                         'x_text.pdf': b'text'})
        _db, doc = ingest_item(item)
        assert doc is not None
        assert doc['pdf_url'] == PDF_URL

    def test_an_item_without_a_pdf_is_skipped(self) -> None:
        db, doc = ingest_item(FakeItem({DJVU: DJVU_BYTES}))
        assert doc is None
        assert db.saves == 0

    def test_download_xml_false_attaches_only_the_pdf(self) -> None:
        db, doc = ingest_item(scan(), download_xml=False)
        assert doc is not None
        assert (doc['_id'], 'article.xml') not in db.attachments
        assert (doc['_id'], 'article.pdf') in db.attachments

    def test_a_failed_pdf_download_attaches_nothing(self) -> None:
        item = FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES},
                        failing={PDF})
        db, _doc = ingest_item(item)
        assert db.attachments == {}


class TestExistingItem:

    def existing(self, attachments: List[str],
                 **fields: Any) -> Tuple[FakeDb, str]:
        from uuid import NAMESPACE_URL, uuid5
        doc_id = uuid5(NAMESPACE_URL, PDF_URL).hex
        db = FakeDb()
        db.seed({'_id': doc_id, 'pdf_url': PDF_URL, 'xml_url': XML_URL,
                 **fields}, attachments)
        return db, doc_id

    def test_complete_record_is_not_downloaded_again(self) -> None:
        db, _doc_id = self.existing(['article.pdf', 'article.xml'])
        item = scan()
        ingest_item(item, db)
        assert item.downloaded == []

    def test_missing_xml_is_added(self) -> None:
        db, doc_id = self.existing(['article.pdf'])
        item = scan()
        ingest_item(item, db)
        assert item.downloaded == [DJVU]
        assert db.attachments[(doc_id, 'article.xml')] == DJVU_BYTES


class TestDates:

    @pytest.mark.parametrize('raw,expected', [
        ('1889-06-15', '1889-06-15'),
        ('1889-06', '1889-06-01'),
        ('1889', '1889-01-01'),
        (' 1889 ', '1889-01-01'),
        ('June 1889', None),
        ('', None),
    ])
    def test_parse_date(self, raw: str, expected: Optional[str]) -> None:
        assert make_ingestor(FakeDb())._parse_date(raw) == expected

    @pytest.mark.parametrize('raw,expected', [
        ('1889-06-01', '1889'), (None, None), ('', None), ('n.d.', None),
    ])
    def test_extract_year(self, raw: Optional[str],
                          expected: Optional[str]) -> None:
        assert make_ingestor(FakeDb())._extract_year(raw) == expected


class TestIngest:

    def run(self, identifiers: List[str], **kwargs: Any) -> List[str]:
        ingestor = make_ingestor(FakeDb(), **kwargs)
        seen: List[str] = []

        def record(identifier: str) -> None:
            seen.append(identifier)
            if identifier == 'broken':
                raise RuntimeError('bad item')

        results: Iterator[Dict[str, str]] = iter(
            [{'identifier': i} for i in identifiers])
        with patch('ingestors.internet_archive.ia.search_items',
                   return_value=results) as search, \
                patch.object(ingestor, '_ingest_item', side_effect=record):
            ingestor.ingest()
        search.assert_called_once_with('collection:jstor_jmycology')
        return seen

    def test_every_item_is_ingested(self) -> None:
        assert self.run(['a', 'b', 'c']) == ['a', 'b', 'c']

    def test_limit(self) -> None:
        """bin/ingest.py passes --limit to every ingestor as ``limit=``.
        On 2026-12-04 ``--limit 3`` against sydowia-ia processed all
        249 items because this class called it ``max_items``."""
        assert self.run(['a', 'b', 'c'], limit=2) == ['a', 'b']

    def test_a_failing_item_does_not_stop_the_rest(self) -> None:
        assert self.run(['a', 'broken', 'c']) == ['a', 'broken', 'c']

    def test_a_collection_is_required(self) -> None:
        ingestor = InternetArchiveIngestor(
            db=FakeDb(), user_agent='test', robot_parser=MagicMock(),
            verbosity=0)
        with pytest.raises(ValueError):
            ingestor.ingest()


class TestUrls:

    def test_format_urls_read_the_base_dict(self) -> None:
        ingestor = make_ingestor(FakeDb())
        base = {'pdf_url': PDF_URL, 'url': 'https://archive.org/details/x'}
        assert ingestor.format_pdf_url(base) == PDF_URL
        assert ingestor.format_human_url(base) == (
            'https://archive.org/details/x')
        assert ingestor.format_pdf_url({}) == ''
        assert ingestor.format_human_url({}) == ''


# ---------------------------------------------------------------------
# New: the document says what its XML is
# ---------------------------------------------------------------------

DJVU_FIELDS = {'xml_format': 'djvu', 'is_jats': False, 'is_taxpub': False,
               'xml_available': True}


def format_fields(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    assert doc is not None
    return {k: doc[k] for k in FORMAT_FIELDS if k in doc}


class TestFormatFields:

    def test_an_attached_djvu_is_labelled(self) -> None:
        _db, doc = ingest_item(scan())
        assert format_fields(doc) == DJVU_FIELDS

    def test_an_item_without_djvu_has_no_xml(self) -> None:
        _db, doc = ingest_item(FakeItem({PDF: PDF_BYTES}))
        assert format_fields(doc) == {'xml_available': False}

    def test_a_failed_xml_download_has_no_xml(self) -> None:
        item = FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES},
                        failing={DJVU})
        _db, doc = ingest_item(item)
        assert format_fields(doc) == {'xml_available': False}

    def test_an_xml_download_that_leaves_no_file_has_no_xml(self) -> None:
        item = FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES},
                        vanishing={DJVU})
        _db, doc = ingest_item(item)
        assert format_fields(doc) == {'xml_available': False}

    def test_download_xml_false_writes_no_format_fields(self) -> None:
        """The XML was never looked for, so nothing is known about it."""
        _db, doc = ingest_item(scan(), download_xml=False)
        assert format_fields(doc) == {}

    def test_an_xml_added_to_an_existing_record_is_labelled(self) -> None:
        db, doc_id = TestExistingItem().existing(['article.pdf'])
        ingest_item(scan(), db)
        assert format_fields(db.docs[doc_id]) == DJVU_FIELDS

    def test_a_complete_unlabelled_record_is_labelled_without_download(
            self) -> None:
        """Re-ingesting heals documents ingested before labelling."""
        db, doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'])
        item = scan()
        ingest_item(item, db)
        assert item.downloaded == []
        assert format_fields(db.docs[doc_id]) == DJVU_FIELDS

    def test_a_complete_labelled_record_is_not_saved_again(self) -> None:
        db, _doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'], source='internet-archive',
            journal='The Journal of Mycology', **DJVU_FIELDS)
        ingest_item(scan(), db, journal='journal-of-mycology')
        assert db.saves == 0


# ---------------------------------------------------------------------
# New: the document says where it came from
# ---------------------------------------------------------------------

class TestProvenance:
    """``journal`` is the display name, as everywhere else in the corpus
    ('MycoKeys', 'Mycologia'), looked up from the collection config's
    ``journal`` slug in ``PublicationRegistry.JOURNALS``.  ``source``
    is the config's ``source``, fixed here as ``bhl`` is in the BHL
    ingestor, because bin/ingest.py does not pass ``source`` through.
    On 2026-12-04 none of the 1 061 production IA documents had
    ``source``, and the 249 Sydowia ones had no ``journal``."""

    @pytest.mark.parametrize('slug,name', [
        ('journal-of-mycology', 'The Journal of Mycology'),
        ('sydowia', 'Sydowia'),
    ])
    def test_journal_is_the_display_name(self, slug: str,
                                         name: str) -> None:
        _db, doc = ingest_item(scan(), journal=slug)
        assert doc is not None
        assert doc['journal'] == name

    def test_source(self) -> None:
        _db, doc = ingest_item(scan())
        assert doc is not None
        assert doc['source'] == 'internet-archive'

    def test_no_journal_configured_writes_none(self) -> None:
        _db, doc = ingest_item(scan())
        assert doc is not None
        assert 'journal' not in doc

    def test_an_unknown_journal_slug_is_refused(self) -> None:
        """A typo in the collection config should fail loudly, not
        write an unknown journal into every record."""
        with pytest.raises(ValueError):
            make_ingestor(FakeDb(), journal='no-such-journal')

    def test_a_complete_record_without_them_gets_them(self) -> None:
        db, doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'], **DJVU_FIELDS)
        item = scan()
        ingest_item(item, db, journal='sydowia')
        assert item.downloaded == []
        assert db.docs[doc_id]['journal'] == 'Sydowia'
        assert db.docs[doc_id]['source'] == 'internet-archive'

    def test_an_existing_journal_is_kept(self) -> None:
        db, doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'], journal='Sydowia Beih.')
        ingest_item(scan(), db, journal='sydowia')
        assert db.docs[doc_id]['journal'] == 'Sydowia Beih.'


# ---------------------------------------------------------------------
# New: force downloads again and replaces the attachments
# ---------------------------------------------------------------------

NEW_PDF = b'%PDF-1.4 rescanned'
NEW_DJVU = (b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<!DOCTYPE DjVuXML>\n<DjVuXML><BODY>new</BODY></DjVuXML>')


def rescan() -> FakeItem:
    return FakeItem({PDF: NEW_PDF, DJVU: NEW_DJVU})


class TestForce:

    def test_a_complete_record_is_downloaded_and_replaced(self) -> None:
        db, doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'])
        item = rescan()
        ingest_item(item, db, force=True)
        assert sorted(item.downloaded) == sorted([PDF, DJVU])
        assert db.attachments[(doc_id, 'article.pdf')] == NEW_PDF
        assert db.attachments[(doc_id, 'article.xml')] == NEW_DJVU
        assert format_fields(db.docs[doc_id]) == DJVU_FIELDS

    def test_force_without_xml_replaces_only_the_pdf(self) -> None:
        db, doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'])
        item = rescan()
        ingest_item(item, db, force=True, download_xml=False)
        assert item.downloaded == [PDF]
        assert db.attachments[(doc_id, 'article.pdf')] == NEW_PDF

    def test_force_on_a_new_item_is_an_ordinary_ingest(self) -> None:
        db, doc = ingest_item(rescan(), force=True)
        assert doc is not None
        assert db.attachments[(doc['_id'], 'article.pdf')] == NEW_PDF

    def test_without_force_a_complete_record_is_left_alone(self) -> None:
        db, doc_id = TestExistingItem().existing(
            ['article.pdf', 'article.xml'])
        item = rescan()
        ingest_item(item, db)
        assert item.downloaded == []
        assert (doc_id, 'article.pdf') not in db.attachments


# ---------------------------------------------------------------------
# Cryptogamie from the Internet Archive (operator, 2026-12-06)
# ---------------------------------------------------------------------

class TestQuery:
    """The Muséum national d'Histoire naturelle's issues of Cryptogamie
    Mycologie and Revue de mycologie are in no collection of their own;
    a source names them with an Internet Archive search query instead."""

    def search(self, **kwargs: Any) -> str:
        ingestor = InternetArchiveIngestor(
            db=FakeDb(), user_agent='test', robot_parser=MagicMock(),
            verbosity=0, **kwargs)
        with patch('ingestors.internet_archive.ia.search_items',
                   return_value=iter([])) as search:
            ingestor.ingest()
        query: str = search.call_args.args[0]
        return query

    @pytest.mark.xfail(strict=True, raises=ValueError,
                       reason='no query option yet: a collection is '
                              'required')
    def test_a_query_alone(self) -> None:
        assert self.search(query='creator:"X" AND title:"Y"') == (
            'creator:"X" AND title:"Y"')

    @pytest.mark.xfail(strict=True, raises=AssertionError,
                       reason='no query option yet: it is ignored')
    def test_a_query_narrows_a_collection(self) -> None:
        assert self.search(collection='biodiversity',
                           query='title:"Y"') == (
            'collection:biodiversity AND (title:"Y")')

    def test_a_collection_alone_is_unchanged(self) -> None:
        assert self.search(collection='pub_sydowia') == (
            'collection:pub_sydowia')


MNHN = {'title': 'Cryptogamie. Mycologie',
        'date': '1980-01-01T00:00:00Z',
        'contributor': "Muséum national d'Histoire naturelle"}


class TestMnhnVolume:
    """The MNHN uploads carry the first year of the run as every issue's
    ``date`` (1980 for all 74 Cryptogamie issues, 1936 for all 155 Revue
    de mycologie issues, 2026-12-06).  The issue's own year, volume and
    number are in ``volume``: ``t.14 : no.2 (1993)``."""

    @pytest.mark.xfail(strict=True, raises=AssertionError,
                       reason='volume strings not parsed yet')
    @pytest.mark.parametrize('volume, expected', [
        ('t.14 : no.2 (1993)', ('14', '2', '1993')),
        ('t.12:no.3 (1947)', ('12', '3', '1947')),
        ('t.5 : no.1-2 (1984)', ('5', '1-2', '1984')),
    ])
    def test_volume_number_and_year_come_from_the_volume(
            self, volume: str, expected: Tuple[str, str, str]) -> None:
        _db, doc = ingest_item(FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES},
                                        {**MNHN, 'volume': volume}))
        assert doc is not None
        assert (doc.get('volume'), doc.get('number'),
                doc.get('year')) == expected

    def test_the_placeholder_date_is_not_written(self) -> None:
        """True today only because ``_parse_date`` does not read the
        ISO timestamp; it must stay true if it learns to."""
        _db, doc = ingest_item(FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES},
                                        {**MNHN,
                                         'volume': 't.14 : no.2 (1993)'}))
        assert doc is not None
        assert 'publication_date' not in doc

    def test_an_unrecognised_volume_is_kept_as_it_is(self) -> None:
        _db, doc = ingest_item(FakeItem({PDF: PDF_BYTES, DJVU: DJVU_BYTES},
                                        {**MNHN, 'volume': 'Suppl. 3'}))
        assert doc is not None
        assert doc['volume'] == 'Suppl. 3'
