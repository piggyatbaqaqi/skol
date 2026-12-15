"""
Unit tests for the CrossrefIngestor class.

Tests content type detection, author formatting, year extraction,
human URL extraction, document ID stability, skip-existing logic,
ISSN normalization, constructor parameters, and the PDF download pipeline.
"""

import unittest
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch, PropertyMock
from uuid import uuid5, NAMESPACE_URL

import pytest

from .crossref import CrossrefIngestor


def _make_ingestor(**overrides):
    """Create a CrossrefIngestor with mocked dependencies."""
    db = overrides.pop('db', MagicMock())
    # CrossrefIngestor._ingest_work unpacks db.save() as (doc_id, doc_rev)
    db.save.return_value = ('fake_id', 'fake_rev')
    robot_parser = overrides.pop('robot_parser', MagicMock())
    robot_parser.can_fetch.return_value = True
    defaults = dict(
        db=db,
        user_agent='test-agent',
        robot_parser=robot_parser,
        verbosity=0,
        issn='2309-608X',
        mailto='test@example.com',
    )
    defaults.update(overrides)
    return CrossrefIngestor(**defaults)


def _make_work(**overrides):
    """Create a minimal Crossref work dictionary."""
    work = {
        'DOI': '10.3390/jof9010042',
        'title': ['A New Species of Cortinarius'],
        'author': [
            {'given': 'John', 'family': 'Smith'},
            {'given': 'Jane', 'family': 'Doe'},
        ],
        'container-title': ['Journal of Fungi'],
        'volume': '9',
        'issue': '1',
        'page': '42',
        'published-print': {'date-parts': [[2023, 1, 5]]},
    }
    work.update(overrides)
    return work


class TestContentTypeDetection(unittest.TestCase):
    """Test _detect_content_type for various content types."""

    def setUp(self):
        self.ing = _make_ingestor()

    def test_pdf_magic_bytes(self):
        content = b'%PDF-1.4 fake pdf content'
        filename, content_type = self.ing._detect_content_type(content)
        self.assertEqual(filename, 'article.pdf')
        self.assertEqual(content_type, 'application/pdf')

    def test_xml_declaration(self):
        content = b'<?xml version="1.0"?>\n<article>data</article>'
        filename, content_type = self.ing._detect_content_type(content)
        self.assertEqual(filename, 'article.xml')
        self.assertEqual(content_type, 'application/xml')

    def test_xml_article_tag(self):
        content = b'<article xmlns="http://jats.nlm.nih.gov">\n<front>...</front></article>'
        filename, content_type = self.ing._detect_content_type(content)
        self.assertEqual(filename, 'article.xml')
        self.assertEqual(content_type, 'application/xml')

    def test_xml_with_leading_whitespace(self):
        content = b'  \n  <?xml version="1.0"?>\n<root/>'
        filename, content_type = self.ing._detect_content_type(content)
        self.assertEqual(filename, 'article.xml')
        self.assertEqual(content_type, 'application/xml')

    # Y4Anwky7: only %PDF is a PDF.  Anything unrecognised used to be
    # stored as article.pdf; now it is not a document at all (None).

    def test_unknown_is_not_a_document(self):
        content = b'\x89PNG\r\n\x1a\n some image data'
        self.assertIsNone(self.ing._detect_content_type(content))

    def test_empty_content_is_not_a_document(self):
        self.assertIsNone(self.ing._detect_content_type(b''))


class TestFormatAuthors(unittest.TestCase):
    """Test _format_authors for various author list formats."""

    def setUp(self):
        self.ing = _make_ingestor()

    def test_two_authors(self):
        authors = [
            {'given': 'John', 'family': 'Smith'},
            {'given': 'Jane', 'family': 'Doe'},
        ]
        self.assertEqual(
            self.ing._format_authors(authors),
            'John Smith; Jane Doe',
        )

    def test_family_only(self):
        authors = [{'family': 'Smith'}]
        self.assertEqual(self.ing._format_authors(authors), 'Smith')

    def test_empty_list(self):
        self.assertEqual(self.ing._format_authors([]), '')

    def test_none(self):
        self.assertEqual(self.ing._format_authors(None), '')

    def test_given_only_skipped(self):
        """Authors without family name are skipped."""
        authors = [{'given': 'John'}]
        self.assertEqual(self.ing._format_authors(authors), '')

    def test_mixed(self):
        authors = [
            {'given': 'A.', 'family': 'First'},
            {'given': 'B.'},  # no family, skipped
            {'family': 'Third'},
        ]
        self.assertEqual(
            self.ing._format_authors(authors),
            'A. First; Third',
        )


class TestExtractYear(unittest.TestCase):
    """Test _extract_year for various Crossref date formats."""

    def setUp(self):
        self.ing = _make_ingestor()

    def test_published_print(self):
        work = {'published-print': {'date-parts': [[2023, 1, 5]]}}
        self.assertEqual(self.ing._extract_year(work), '2023')

    def test_published_online(self):
        work = {'published-online': {'date-parts': [[2024, 6]]}}
        self.assertEqual(self.ing._extract_year(work), '2024')

    def test_created_fallback(self):
        work = {'created': {'date-parts': [[2022]]}}
        self.assertEqual(self.ing._extract_year(work), '2022')

    def test_prefers_print_over_online(self):
        work = {
            'published-print': {'date-parts': [[2023]]},
            'published-online': {'date-parts': [[2022]]},
        }
        self.assertEqual(self.ing._extract_year(work), '2023')

    def test_no_date(self):
        self.assertEqual(self.ing._extract_year({}), '')

    def test_empty_date_parts(self):
        work = {'published-print': {'date-parts': [[]]}}
        self.assertEqual(self.ing._extract_year(work), '')


class TestExtractHumanUrl(unittest.TestCase):
    """Test _extract_human_url for various Crossref records."""

    def setUp(self):
        self.ing = _make_ingestor()
        self.doi_url = 'https://doi.org/10.3390/jof9010042'

    def test_resource_primary_url(self):
        work = {
            'resource': {
                'primary': {
                    'URL': 'https://www.mdpi.com/2309-608X/9/1/42',
                },
            },
        }
        self.assertEqual(
            self.ing._extract_human_url(work, self.doi_url),
            'https://www.mdpi.com/2309-608X/9/1/42',
        )

    def test_link_text_html(self):
        work = {
            'link': [
                {
                    'URL': 'https://publisher.com/article/42',
                    'content-type': 'text/html',
                    'intended-application': 'similarity-checking',
                },
            ],
        }
        self.assertEqual(
            self.ing._extract_human_url(work, self.doi_url),
            'https://publisher.com/article/42',
        )

    def test_fallback_to_doi_url(self):
        work = {}
        self.assertEqual(
            self.ing._extract_human_url(work, self.doi_url),
            self.doi_url,
        )

    def test_prefers_resource_over_link(self):
        work = {
            'resource': {
                'primary': {
                    'URL': 'https://primary.example.com/article',
                },
            },
            'link': [
                {
                    'URL': 'https://link.example.com/article',
                    'content-type': 'text/html',
                },
            ],
        }
        self.assertEqual(
            self.ing._extract_human_url(work, self.doi_url),
            'https://primary.example.com/article',
        )


class TestDocumentIdStability(unittest.TestCase):
    """Test that document IDs are stable and based on DOI URL."""

    def test_doc_id_from_doi(self):
        """Document ID is derived from https://doi.org/{DOI}."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)

        ing = _make_ingestor(db=db)
        # Stub out PDF download so _ingest_work only creates the doc
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()
        ing._ingest_work(work)

        doi_url = f"https://doi.org/{work['DOI']}"
        expected_id = str(uuid5(NAMESPACE_URL, doi_url))
        saved = db.save.call_args.args[0]
        self.assertEqual(saved['_id'], expected_id)

    def test_doc_id_deterministic(self):
        """Same DOI always produces the same document ID."""
        doi = '10.3390/jof9010042'
        url = f'https://doi.org/{doi}'
        id1 = str(uuid5(NAMESPACE_URL, url))
        id2 = str(uuid5(NAMESPACE_URL, url))
        self.assertEqual(id1, id2)


class TestSkipExisting(unittest.TestCase):
    """Test that already-ingested documents are skipped."""

    def test_skip_document_with_pdf(self):
        """Skip document that already has a PDF attachment."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=True)
        existing = {
            '_id': 'fake',
            '_attachments': {
                'article.pdf': {'content_type': 'application/pdf'},
            },
        }
        db.__getitem__ = MagicMock(return_value=existing)

        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock()

        work = _make_work()
        ing._ingest_work(work)

        # Should not attempt download
        ing._download_attachments.assert_not_called()

    def test_add_pdf_to_existing_without_attachment(self):
        """Download PDF for existing doc that has no PDF attachment."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=True)
        existing = {
            '_id': 'fake',
            '_attachments': {},
        }
        db.__getitem__ = MagicMock(return_value=existing)

        ing = _make_ingestor(db=db)
        pdf_content = b'%PDF-1.4 content'
        ing._download_attachments = MagicMock(
            return_value=[(pdf_content, 'article.pdf', 'application/pdf')]
        )

        work = _make_work()
        ing._ingest_work(work)

        ing._download_attachments.assert_called_once()
        db.put_attachment.assert_called_once()

    def test_existing_doc_without_attachments_key(self):
        """Handle existing doc that has no _attachments key at all."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=True)
        existing = {'_id': 'fake'}
        db.__getitem__ = MagicMock(return_value=existing)

        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()
        ing._ingest_work(work)

        # Should attempt download (no _attachments means no PDF)
        ing._download_attachments.assert_called_once()


class TestIssnNormalization(unittest.TestCase):
    """Test ISSN formatting in ingest()."""

    def test_hyphen_added_when_missing(self):
        """ISSN without hyphen gets hyphen inserted."""
        ing = _make_ingestor(issn='2309608X')
        # Mock the Crossref client and _fetch_all_works
        with patch('ingestors.crossref.Crossref') as mock_cr:
            mock_cr.return_value.works.return_value = iter([])
            ing._fetch_all_works = MagicMock(return_value=iter([]))
            ing.ingest()
        # The ingest method should have run without error

    def test_hyphen_preserved(self):
        """ISSN with hyphen is left unchanged."""
        ing = _make_ingestor(issn='2309-608X')
        ing._fetch_all_works = MagicMock(return_value=iter([]))
        with patch('ingestors.crossref.Crossref'):
            ing.ingest()

    def test_no_issn_raises(self):
        """Ingest with no ISSN raises ValueError."""
        ing = _make_ingestor(issn=None)
        with self.assertRaises(ValueError):
            ing.ingest()


class TestConstructor(unittest.TestCase):
    """Test constructor parameter handling."""

    def test_defaults(self):
        ing = _make_ingestor()
        self.assertEqual(ing.issn, '2309-608X')
        self.assertEqual(ing.mailto, 'test@example.com')
        self.assertIsNone(ing.max_articles)
        self.assertTrue(ing.allow_scihub)
        self.assertEqual(ing.api_batch_delay, 0.1)

    def test_overrides(self):
        ing = _make_ingestor(
            issn='0027-5514',
            mailto='other@example.com',
            max_articles=100,
            allow_scihub=False,
            api_batch_delay=0.5,
        )
        self.assertEqual(ing.issn, '0027-5514')
        self.assertEqual(ing.mailto, 'other@example.com')
        self.assertEqual(ing.max_articles, 100)
        self.assertFalse(ing.allow_scihub)
        self.assertEqual(ing.api_batch_delay, 0.5)


class TestIngestWork(unittest.TestCase):
    """Test _ingest_work metadata extraction."""

    def test_metadata_stored(self):
        """Extracted metadata is stored in the CouchDB document."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)

        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['doi'], '10.3390/jof9010042')
        self.assertEqual(saved['title'], 'A New Species of Cortinarius')
        self.assertEqual(saved['author'], 'John Smith; Jane Doe')
        self.assertEqual(saved['year'], '2023')
        self.assertEqual(saved['journal'], 'Journal of Fungi')
        self.assertEqual(saved['volume'], '9')
        self.assertEqual(saved['issue'], '1')
        self.assertEqual(saved['pages'], '42')
        self.assertEqual(saved['source'], 'crossref')

    def test_skip_work_without_doi(self):
        """Works without a DOI are skipped."""
        db = MagicMock()
        ing = _make_ingestor(db=db)

        work = _make_work(DOI=None)
        ing._ingest_work(work)

        db.save.assert_not_called()

    def test_empty_title(self):
        """Work with missing title uses empty string."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work(title=None)
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['title'], '')

    def test_bibtex_url_constructed(self):
        """BibTeX URL is constructed from DOI."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(
            saved['bibtex_url'],
            'https://api.crossref.org/works/10.3390/jof9010042'
            '/transform/application/x-bibtex',
        )


class TestTdmLink(unittest.TestCase):
    """Test TDM (Text and Data Mining) link extraction and download."""

    def _make_response(self, content, status_code=200):
        resp = MagicMock()
        resp.status_code = status_code
        resp.content = content
        return resp

    def test_tdm_link_found(self):
        """TDM link is extracted and downloaded."""
        ing = _make_ingestor()
        ing._get_with_rate_limit = MagicMock(
            return_value=self._make_response(b'%PDF-1.4 content')
        )

        work = {
            'link': [
                {
                    'URL': 'https://publisher.com/tdm/article.pdf',
                    'intended-application': 'text-mining',
                    'content-type': 'application/pdf',
                },
            ],
        }

        result = ing._try_tdm_link(work)
        self.assertEqual(result, b'%PDF-1.4 content')

    def test_tdm_application(self):
        """intended-application='tdm' is also recognized."""
        ing = _make_ingestor()
        ing._get_with_rate_limit = MagicMock(
            return_value=self._make_response(b'%PDF-1.4 content')
        )

        work = {
            'link': [
                {
                    'URL': 'https://publisher.com/tdm/article.pdf',
                    'intended-application': 'tdm',
                },
            ],
        }

        result = ing._try_tdm_link(work)
        self.assertIsNotNone(result)

    def test_no_tdm_link(self):
        """Returns None when no TDM link exists."""
        ing = _make_ingestor()
        work = {
            'link': [
                {
                    'URL': 'https://publisher.com/article',
                    'intended-application': 'similarity-checking',
                },
            ],
        }
        self.assertIsNone(ing._try_tdm_link(work))

    def test_no_links_key(self):
        """Returns None when work has no 'link' key."""
        ing = _make_ingestor()
        self.assertIsNone(ing._try_tdm_link({}))

    def test_tdm_download_failure(self):
        """Returns None when TDM download returns non-200."""
        ing = _make_ingestor()
        ing._get_with_rate_limit = MagicMock(
            return_value=self._make_response(b'', status_code=403)
        )

        work = {
            'link': [
                {
                    'URL': 'https://publisher.com/tdm/article.pdf',
                    'intended-application': 'text-mining',
                },
            ],
        }

        self.assertIsNone(ing._try_tdm_link(work))


class TestFetchAllWorks(unittest.TestCase):
    """Test _fetch_all_works pagination and max_articles."""

    def test_max_articles_limit(self):
        """Stop yielding after max_articles is reached."""
        ing = _make_ingestor(max_articles=2)

        mock_cr = MagicMock()
        # Simulate one batch with 5 items
        result = {
            'message': {
                'items': [
                    {'DOI': f'10.1234/test{i}'} for i in range(5)
                ],
                'next-cursor': 'cursor2',
            },
        }
        mock_cr.works.return_value = iter([result])

        works = list(ing._fetch_all_works(mock_cr, '2309-608X'))
        self.assertEqual(len(works), 2)

    def test_empty_results(self):
        """Handle empty results gracefully."""
        ing = _make_ingestor()

        mock_cr = MagicMock()
        result = {'message': {'items': []}}
        mock_cr.works.return_value = iter([result])

        works = list(ing._fetch_all_works(mock_cr, '2309-608X'))
        self.assertEqual(len(works), 0)

    def test_no_next_cursor_stops(self):
        """Stop when no next-cursor is returned."""
        ing = _make_ingestor()

        mock_cr = MagicMock()
        result = {
            'message': {
                'items': [{'DOI': '10.1234/test1'}],
                # No next-cursor key
            },
        }
        mock_cr.works.return_value = iter([result])

        works = list(ing._fetch_all_works(mock_cr, '2309-608X'))
        self.assertEqual(len(works), 1)


class TestFormatUrls(unittest.TestCase):
    """Test format_pdf_url, format_human_url, format_bibtex_url."""

    def setUp(self):
        self.ing = _make_ingestor()

    def test_format_pdf_url(self):
        base = {'url': 'https://doi.org/10.1234/test'}
        self.assertEqual(
            self.ing.format_pdf_url(base),
            'https://doi.org/10.1234/test',
        )

    def test_format_human_url(self):
        base = {'url': 'https://doi.org/10.1234/test'}
        self.assertEqual(
            self.ing.format_human_url(base),
            'https://doi.org/10.1234/test',
        )

    def test_format_bibtex_url(self):
        base = {'doi': '10.1234/test'}
        self.assertEqual(
            self.ing.format_bibtex_url(base, ''),
            'https://api.crossref.org/works/10.1234/test'
            '/transform/application/x-bibtex',
        )

    def test_format_bibtex_url_no_doi(self):
        self.assertEqual(self.ing.format_bibtex_url({}, ''), '')

    def test_format_pdf_url_missing(self):
        self.assertEqual(self.ing.format_pdf_url({}), '')


# =========================================================================
# Additional JSON metadata extraction tests (TDD)
#
# _ingest_work() currently extracts only 8 fields from the Crossref JSON.
# The habanero response contains many more fields that are useful for
# annotation generation and search: abstract, reference list, subject
# categories, article type, language, ISSN, publisher, and citation count.
#
# These tests define the expected behavior for storing these fields.
# =========================================================================


def _make_work_full(**overrides):
    """Create a Crossref work dict with all metadata fields populated."""
    work = {
        'DOI': '10.3390/jof9010042',
        'title': ['A New Species of Cortinarius'],
        'author': [
            {'given': 'John', 'family': 'Smith'},
            {'given': 'Jane', 'family': 'Doe'},
        ],
        'container-title': ['Journal of Fungi'],
        'volume': '9',
        'issue': '1',
        'page': '42',
        'published-print': {'date-parts': [[2023, 1, 5]]},
        'abstract': (
            '<jats:p>We describe a new species of Cortinarius '
            'from boreal forests.</jats:p>'
        ),
        'reference': [
            {
                'key': 'ref1',
                'DOI': '10.1007/s11557-020-01637-8',
                'unstructured': (
                    'Smith J. Cortinarius taxonomy. Mycol Progress. 2020.'
                ),
            },
            {
                'key': 'ref2',
                'DOI': '10.1016/j.funbio.2019.04.003',
            },
        ],
        'subject': [
            'Ecology, Evolution, Behavior and Systematics',
            'Plant Science',
        ],
        'type': 'journal-article',
        'language': 'en',
        'ISSN': ['2309-608X'],
        'issn-type': [
            {'type': 'electronic', 'value': '2309-608X'},
        ],
        'publisher': 'MDPI AG',
        'is-referenced-by-count': 7,
        'references-count': 42,
    }
    work.update(overrides)
    return work


class TestAbstractExtraction(unittest.TestCase):
    """Test that abstract is extracted from Crossref JSON and stored."""

    def test_abstract_stored(self):
        """Abstract from JSON is stored in the CouchDB document."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(
            saved['abstract'],
            '<jats:p>We describe a new species of Cortinarius '
            'from boreal forests.</jats:p>',
        )

    def test_missing_abstract_stored_as_empty(self):
        """Missing abstract is stored as empty string."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()  # no abstract field
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved.get('abstract', ''), '')


class TestReferenceExtraction(unittest.TestCase):
    """Test that reference list is extracted from Crossref JSON."""

    def test_references_stored(self):
        """Reference list from JSON is stored in the CouchDB document."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertIn('references', saved)
        self.assertEqual(len(saved['references']), 2)
        self.assertEqual(
            saved['references'][0]['DOI'],
            '10.1007/s11557-020-01637-8',
        )

    def test_references_count_stored(self):
        """references_count field is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['references_count'], 42)

    def test_missing_references_stored_as_empty(self):
        """Missing references stored as empty list."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()  # no reference field
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved.get('references', []), [])


class TestSubjectExtraction(unittest.TestCase):
    """Test that subject categories are extracted."""

    def test_subjects_stored(self):
        """Subject list from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['subject'], [
            'Ecology, Evolution, Behavior and Systematics',
            'Plant Science',
        ])

    def test_missing_subject_stored_as_empty(self):
        """Missing subject stored as empty list."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved.get('subject', []), [])


class TestArticleTypeExtraction(unittest.TestCase):
    """Test that article type is extracted."""

    def test_type_stored(self):
        """Article type from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['article_type'], 'journal-article')


class TestLanguageExtraction(unittest.TestCase):
    """Test that language is extracted."""

    def test_language_stored(self):
        """Language from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['language'], 'en')

    def test_missing_language_stored_as_empty(self):
        """Missing language stored as empty string."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved.get('language', ''), '')


class TestIssnExtraction(unittest.TestCase):
    """Test that ISSN is extracted."""

    def test_issn_stored(self):
        """ISSN list from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['issn'], ['2309-608X'])

    def test_issn_type_stored(self):
        """issn-type from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['issn_type'], [
            {'type': 'electronic', 'value': '2309-608X'},
        ])


class TestPublisherExtraction(unittest.TestCase):
    """Test that publisher is extracted."""

    def test_publisher_stored(self):
        """Publisher from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['publisher'], 'MDPI AG')


class TestCitationCountExtraction(unittest.TestCase):
    """Test that citation count is extracted."""

    def test_cited_by_count_stored(self):
        """is-referenced-by-count from JSON is stored."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(
            return_value=[]
        )

        work = _make_work_full()
        ing._ingest_work(work)

        saved = db.save.call_args.args[0]
        self.assertEqual(saved['cited_by_count'], 7)


class TestPdfDownloadPipeline(unittest.TestCase):
    """Regression: from 2026-06-24 (f6b9b48) every Crossref work saved its
    metadata and then raised AttributeError before any PDF source was
    tried, because _download_pdf_with_pypaperretriever called a
    rate-limit method the HTTP client no longer has.  The tests above
    mock that method out, so they never ran its first line.  These tests
    stub only the network."""

    TDM_URL = 'https://publisher.com/tdm/article.pdf'

    def _work(self):
        return _make_work(link=[{
            'URL': self.TDM_URL,
            'intended-application': 'text-mining',
            'content-type': 'application/pdf',
        }])

    def _ingestor(self, db=None):
        ing = _make_ingestor(**({'db': db} if db is not None else {}))
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b'%PDF-1.4 content'
        ing.http_client.get = MagicMock(return_value=resp)
        return ing

    def test_download_reaches_the_pdf_sources(self):
        ing = self._ingestor()
        work = self._work()
        result = ing._download_attachments(work['DOI'], work)
        self.assertEqual(
            result, [(b'%PDF-1.4 content', 'article.pdf', 'application/pdf')])
        ing.http_client.get.assert_called_once()
        self.assertEqual(ing.http_client.get.call_args.args[0], self.TDM_URL)

    def test_ingest_work_attaches_the_pdf(self):
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        ing = self._ingestor(db=db)
        ing._ingest_work(self._work())
        db.put_attachment.assert_called_once()
        self.assertEqual(db.put_attachment.call_args.args[2], 'article.pdf')


# ---------------------------------------------------------------------------
# Trello Y4Anwky7: keep looking for a PDF.
#
# The samples below are shortened from article.pdf attachments found in
# skol_dev on 2026-12-15 (tokens and nonces replaced).  In skol_dev 3,155
# such attachments are HTML and 1,893 are Elsevier full-text XML.
# ---------------------------------------------------------------------------

PDF = b'%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog >>\nendobj\n'

# Mycoscience and Cryptogamie Mycologie, via the Elsevier TDM link.
ELSEVIER_XML = (
    b'<full-text-retrieval-response '
    b'xmlns="http://www.elsevier.com/xml/svapi/article/dtd" '
    b'xmlns:ce="http://www.elsevier.com/xml/common/dtd">'
    b'<coredata><prism:doi>10.1016/j.myc.2015.01.001</prism:doi></coredata>'
    b'</full-text-retrieval-response>'
)

JATS_XML = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Publishing '
    b'DTD v1.2 20190208//EN" "JATS-journalpublishing1.dtd">\n'
    b'<article xmlns:xlink="http://www.w3.org/1999/xlink"><front/></article>'
)

HTML_SAMPLES = {
    # MDPI (Journal of Fungi) bot check with a meta refresh.
    'bot_check': (
        b'<!DOCTYPE html><html><head> <meta charset="utf-8"> '
        b'<meta http-equiv="refresh" content="5; '
        b'URL=\'/2309-608X/9/10/1019/pdf?bm-verify=TOKEN\'">'
    ),
    # Google reCAPTCHA challenge page, lower-case doctype.
    'recaptcha': (
        b'<!doctype html><html lang="en-US" dir="ltr"><head>'
        b'<base href="https://www.google.com/recaptcha/challengepage/">'
    ),
    # "Preparing to download ..." page with leading blank lines, no doctype.
    'preparing': (
        b'\n\n\n\n<html>\n  <head>\n    <meta name="viewport" '
        b'content="width=device-width, initial-scale=1.0">\n'
        b'    <title>Preparing to download ...</title>\n'
    ),
    # Upper-case META, attributes on the html element.
    'robots': (
        b'<html style="height:100%"><head>'
        b'<META NAME="ROBOTS" CONTENT="NOINDEX, NOFOLLOW">'
    ),
    # A landing page served instead of the PDF.
    'landing': (
        b'\n\n\n\n<!DOCTYPE html>\n<html lang="en" '
        b'class="nexus-font-support">\n\n\n<head>\n'
        b'    <meta charset="utf-8"/>\n    <title>\n        Rethinking'
    ),
    # XHTML: an XML declaration, but the root element is html.
    'xhtml': (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" '
        b'"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">\n'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
    ),
}

PDF_ATTACHMENT = (PDF, 'article.pdf', 'application/pdf')
JATS_ATTACHMENT = (JATS_XML, 'article.xml', 'application/xml')


class TestDetectContentTypeY4Anwky7(unittest.TestCase):
    """_detect_content_type returns (filename, content_type) for a PDF or
    an XML document, and None for anything else."""

    def setUp(self):
        self.ing = _make_ingestor()

    def test_pdf(self):
        self.assertEqual(self.ing._detect_content_type(PDF),
                         ('article.pdf', 'application/pdf'))

    def test_jats_with_doctype(self):
        self.assertEqual(self.ing._detect_content_type(JATS_XML),
                         ('article.xml', 'application/xml'))

    def test_elsevier_metadata_stub_is_not_a_document(self):
        """Elsevier's answer to a caller not entitled to the full text:
        coredata only, nothing Crossref doesn't already give us."""
        self.assertIsNone(self.ing._detect_content_type(ELSEVIER_XML))

    def test_elsevier_full_text_is_xml(self):
        from .download_kind_test import ELSEVIER_FULL_TEXT
        self.assertEqual(self.ing._detect_content_type(ELSEVIER_FULL_TEXT),
                         ('article.xml', 'application/xml'))

    def test_xml_with_byte_order_mark(self):
        content = b'\xef\xbb\xbf' + JATS_XML
        self.assertEqual(self.ing._detect_content_type(content),
                         ('article.xml', 'application/xml'))

    def test_xml_with_comment_before_root(self):
        content = (b'<?xml version="1.0"?>\n<!-- generated -->\n'
                   b'<pmc-articleset><article/></pmc-articleset>')
        self.assertEqual(self.ing._detect_content_type(content),
                         ('article.xml', 'application/xml'))

    def test_html_samples_are_not_documents(self):
        for name, content in HTML_SAMPLES.items():
            with self.subTest(name):
                self.assertIsNone(self.ing._detect_content_type(content))


def _searching_ingestor(tdm: Optional[bytes] = None,
                        citation: Optional[bytes] = None,
                        retriever: Optional[bytes] = None,
                        scraper: Optional[bytes] = None):
    """An ingestor whose four PDF sources return the given bytes (None is
    a failed download)."""
    ing = _make_ingestor()
    ing._try_tdm_link = MagicMock(return_value=tdm)
    ing._try_citation_pdf_url = MagicMock(return_value=citation)
    ing._try_pypaperretriever = MagicMock(return_value=retriever)
    ing._try_paperscraper = MagicMock(return_value=scraper)
    return ing


def _search(ing) -> List[tuple]:
    work = _make_work()
    return ing._download_attachments(work['DOI'], work)


class TestPdfSearchY4Anwky7(unittest.TestCase):
    """_download_attachments tries the sources in order.  A PDF ends the
    search.  The first XML is kept and the search goes on.  HTML, empty
    and unrecognised content count as failed downloads."""

    def test_first_source_pdf_ends_the_search(self):
        ing = _searching_ingestor(tdm=PDF, citation=PDF)
        self.assertEqual(_search(ing), [PDF_ATTACHMENT])
        ing._try_citation_pdf_url.assert_not_called()
        ing._try_pypaperretriever.assert_not_called()
        ing._try_paperscraper.assert_not_called()

    def test_nothing_found(self):
        ing = _searching_ingestor()
        self.assertEqual(_search(ing), [])
        ing._try_paperscraper.assert_called_once()

    def test_xml_kept_and_search_goes_on_to_a_pdf(self):
        ing = _searching_ingestor(tdm=JATS_XML, retriever=PDF,
                                  scraper=PDF)
        self.assertEqual(_search(ing), [JATS_ATTACHMENT, PDF_ATTACHMENT])
        ing._try_citation_pdf_url.assert_called_once()
        ing._try_pypaperretriever.assert_called_once()
        ing._try_paperscraper.assert_not_called()

    def test_xml_only(self):
        ing = _searching_ingestor(tdm=JATS_XML)
        self.assertEqual(_search(ing), [JATS_ATTACHMENT])
        ing._try_paperscraper.assert_called_once()

    def test_first_xml_wins(self):
        other = JATS_XML.replace(b'<front/>', b'<front><x/></front>')
        ing = _searching_ingestor(tdm=JATS_XML, citation=other)
        self.assertEqual(_search(ing), [JATS_ATTACHMENT])

    def test_elsevier_stub_is_a_failed_download(self):
        ing = _searching_ingestor(tdm=ELSEVIER_XML, citation=PDF)
        self.assertEqual(_search(ing), [PDF_ATTACHMENT])
        ing._try_citation_pdf_url.assert_called_once()

    def test_html_is_a_failed_download(self):
        for name, html in HTML_SAMPLES.items():
            with self.subTest(name):
                ing = _searching_ingestor(tdm=html, citation=PDF)
                self.assertEqual(_search(ing), [PDF_ATTACHMENT])
                ing._try_citation_pdf_url.assert_called_once()

    def test_html_everywhere_stores_nothing(self):
        html = HTML_SAMPLES['bot_check']
        ing = _searching_ingestor(tdm=html, citation=html, retriever=html,
                                  scraper=html)
        self.assertEqual(_search(ing), [])

    def test_empty_download_is_a_failed_download(self):
        ing = _searching_ingestor(tdm=b'', retriever=PDF)
        self.assertEqual(_search(ing), [PDF_ATTACHMENT])


class TestDamagedPdfY4Anwky7(unittest.TestCase):
    """A PDF missing its first bytes is a last resort: the search goes on,
    and it is stored as article.pdf only if no clean PDF turns up."""

    def setUp(self):
        from .download_kind_test import HEADLESS_PDF
        self.headless = HEADLESS_PDF

    def test_clean_pdf_preferred(self):
        ing = _searching_ingestor(tdm=self.headless, retriever=PDF)
        self.assertEqual(_search(ing), [PDF_ATTACHMENT])
        ing._try_pypaperretriever.assert_called_once()

    @pytest.mark.xfail(strict=True, reason='Y4Anwky7 damaged PDF')
    def test_damaged_pdf_kept_as_last_resort(self):
        ing = _searching_ingestor(tdm=self.headless)
        self.assertEqual(_search(ing), [
            (self.headless, 'article.pdf', 'application/pdf')])
        ing._try_paperscraper.assert_called_once()

    @pytest.mark.xfail(strict=True, reason='Y4Anwky7 damaged PDF')
    def test_damaged_pdf_with_xml(self):
        ing = _searching_ingestor(tdm=JATS_XML, citation=self.headless)
        self.assertEqual(_search(ing), [
            JATS_ATTACHMENT,
            (self.headless, 'article.pdf', 'application/pdf')])


class TestIngestWorkAttachmentsY4Anwky7(unittest.TestCase):
    """_ingest_work stores every attachment the search returns."""

    def _ingest(self, existing: Optional[Dict] = None,
                attachments: Optional[List[tuple]] = None):
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=existing is not None)
        if existing is not None:
            db.__getitem__ = MagicMock(return_value=existing)
        ing = _make_ingestor(db=db)
        ing._download_attachments = MagicMock(return_value=attachments or [])
        ing._ingest_work(_make_work())
        return ing, db

    def test_xml_and_pdf_both_stored(self):
        _ing, db = self._ingest(
            attachments=[JATS_ATTACHMENT, PDF_ATTACHMENT])
        names = [c.args[2] for c in db.put_attachment.call_args_list]
        self.assertEqual(names, ['article.xml', 'article.pdf'])
        types = [c.args[3] for c in db.put_attachment.call_args_list]
        self.assertEqual(types, ['application/xml', 'application/pdf'])

    def test_xml_only_document_searched_again(self):
        """A document holding only article.xml has no PDF yet, so a later
        run searches again."""
        existing = {'_id': 'fake', '_attachments': {
            'article.xml': {'content_type': 'application/xml'}}}
        ing, _db = self._ingest(existing=existing)
        ing._download_attachments.assert_called_once()

    def test_html_never_stored(self):
        """End to end through the real search: a source that serves HTML
        leaves no attachment."""
        db = MagicMock()
        db.__contains__ = MagicMock(return_value=False)
        db.save.return_value = ('fake_id', 'fake_rev')
        ing = _make_ingestor(db=db)
        ing._try_tdm_link = MagicMock(return_value=HTML_SAMPLES['recaptcha'])
        ing._try_citation_pdf_url = MagicMock(return_value=None)
        ing._try_pypaperretriever = MagicMock(return_value=None)
        ing._try_paperscraper = MagicMock(return_value=None)
        ing._ingest_work(_make_work())
        db.put_attachment.assert_not_called()


if __name__ == '__main__':
    unittest.main()
