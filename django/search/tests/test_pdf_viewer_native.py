"""
Tests for the PDF viewer page using the browser's own PDF viewer
(Trello #505, Option B, chosen by the operator 2026-12-04).

@react-pdf-viewer is commercially licensed, archived and pins
pdfjs-dist 3 (GHSA-wgrm-67xf-hhpq).  The page at /pdf/ keeps its header,
title and Download link, and shows the PDF in an <iframe> whose src ends
in ``#page=N``, the open parameter Chrome, Edge and Firefox honour.  An
"open in a new tab" link covers phones, which do not show framed PDFs.

The PDF endpoints are framed by our own page, so they send
``X-Frame-Options: SAMEORIGIN``; every other page keeps Django's DENY.

The treatment branch (/pdf/treatments/<id>/) used to point at
/api/treatments/<id>/pdf/, which does not exist; the route is
/api/taxa/<id>/pdf/ (name ``taxa-pdf``).

Tests marked expectedFailure fail until the change is made.

Run with: python manage.py test search.tests.test_pdf_viewer_native
"""
import re
import unittest
from typing import List, Optional
from unittest import mock

from django.test import Client, TestCase


def _pdf_response() -> mock.MagicMock:
    response = mock.MagicMock(status_code=200, content=b'%PDF-1.5 x')
    response.headers = {'Content-Type': 'application/pdf'}
    return response


def _taxa_response() -> mock.MagicMock:
    response = mock.MagicMock(status_code=200)
    response.json.return_value = {
        '_id': 'taxon_abc',
        'ingest': {'db_name': 'skol_dev', '_id': 'doc1'},
    }
    return response


def _iframe_srcs(html: str) -> List[str]:
    return re.findall(r'<iframe[^>]*\ssrc="([^"]*)"', html)


def _new_tab_href(html: str) -> Optional[str]:
    match = re.search(r'<a[^>]*class="[^"]*open-pdf[^"]*"[^>]*>', html)
    if not match:
        return None
    href = re.search(r'href="([^"]*)"', match.group(0))
    return href.group(1) if href else None


class TestViewerPage(TestCase):

    def setUp(self) -> None:
        self.client = Client()

    def html(self, url: str) -> str:
        resp = self.client.get(url)
        self.assertEqual(resp.status_code, 200)
        html: str = resp.content.decode()
        return html

    @unittest.expectedFailure
    def test_document_is_framed_at_its_page(self) -> None:
        html = self.html('/pdf/?doc_id=abc123&page=7')
        self.assertEqual(_iframe_srcs(html),
                         ['/api/pdf/skol_dev/abc123/article.pdf#page=7'])

    @unittest.expectedFailure
    def test_db_parameter_is_used(self) -> None:
        html = self.html('/pdf/?db=skol_other&doc_id=abc123&page=2')
        self.assertEqual(_iframe_srcs(html),
                         ['/api/pdf/skol_other/abc123/article.pdf#page=2'])

    @unittest.expectedFailure
    def test_page_defaults_to_one(self) -> None:
        html = self.html('/pdf/?doc_id=abc123')
        self.assertEqual(_iframe_srcs(html),
                         ['/api/pdf/skol_dev/abc123/article.pdf#page=1'])

    @unittest.expectedFailure
    def test_a_bad_page_falls_back_to_one(self) -> None:
        """``page`` lands in the URL: only a positive integer is used."""
        for page in ('abc', '0', '-2', '3.5', '3"><script>x</script>'):
            with self.subTest(page=page):
                resp = self.client.get('/pdf/', {'doc_id': 'abc123',
                                                 'page': page})
                html = resp.content.decode()
                self.assertEqual(
                    _iframe_srcs(html),
                    ['/api/pdf/skol_dev/abc123/article.pdf#page=1'])
                self.assertNotIn('<script>x', html)

    @unittest.expectedFailure
    def test_open_in_a_new_tab_link_keeps_the_page(self) -> None:
        html = self.html('/pdf/?doc_id=abc123&page=7')
        self.assertEqual(_new_tab_href(html),
                         '/api/pdf/skol_dev/abc123/article.pdf#page=7')
        self.assertRegex(html, r'class="[^"]*open-pdf[^"]*"[^>]*'
                               r'target="_blank"|target="_blank"[^>]*'
                               r'class="[^"]*open-pdf')

    @unittest.expectedFailure
    def test_download_link(self) -> None:
        html = self.html('/pdf/?doc_id=abc123&page=7')
        self.assertIn(
            'href="/api/pdf/skol_dev/abc123/article.pdf?download=true"',
            html)

    @unittest.expectedFailure
    def test_react_viewer_is_gone(self) -> None:
        html = self.html('/pdf/?doc_id=abc123')
        self.assertNotIn('pdf-viewer-root', html)
        self.assertNotIn('pdf-viewer.bundle.js', html)

    def test_no_document_is_an_error_without_a_frame(self) -> None:
        html = self.html('/pdf/')
        self.assertIn('No document ID provided', html)
        self.assertEqual(_iframe_srcs(html), [])


class TestTreatmentViewerPage(TestCase):

    def setUp(self) -> None:
        self.client = Client()

    @unittest.expectedFailure
    def test_treatment_is_framed_from_the_taxa_pdf_route(self) -> None:
        resp = self.client.get('/pdf/treatments/taxon_abc/?page=3')
        html = resp.content.decode()
        self.assertEqual(
            _iframe_srcs(html),
            ['/api/taxa/taxon_abc/pdf/?treatments_db=skol_taxa_dev#page=3'])

    @unittest.expectedFailure
    def test_treatment_download_link_joins_the_query(self) -> None:
        """``?download=true`` was appended to a URL that already had a
        query string, giving two ``?``."""
        resp = self.client.get('/pdf/treatments/taxon_abc/')
        html = resp.content.decode()
        self.assertIn('href="/api/taxa/taxon_abc/pdf/'
                      '?treatments_db=skol_taxa_dev&amp;download=true"', html)


class TestFraming(TestCase):

    def setUp(self) -> None:
        self.client = Client()

    @unittest.expectedFailure
    def test_document_pdf_may_be_framed_by_our_pages(self) -> None:
        with mock.patch('search.views.requests.get',
                        return_value=_pdf_response()):
            resp = self.client.get('/api/pdf/skol_dev/abc123/')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp['X-Frame-Options'], 'SAMEORIGIN')

    @unittest.expectedFailure
    def test_treatment_pdf_may_be_framed_by_our_pages(self) -> None:
        with mock.patch('search.views.requests.get',
                        side_effect=[_taxa_response(), _pdf_response()]):
            resp = self.client.get('/api/taxa/taxon_abc/pdf/')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp['X-Frame-Options'], 'SAMEORIGIN')

    def test_the_viewer_page_itself_still_denies_framing(self) -> None:
        resp = self.client.get('/pdf/?doc_id=abc123')
        self.assertEqual(resp['X-Frame-Options'], 'DENY')
