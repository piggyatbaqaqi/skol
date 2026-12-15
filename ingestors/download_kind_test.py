"""Tests for ingestors/download_kind.py (Trello Y4Anwky7)."""
from __future__ import annotations

import pytest

from .crossref_test import ELSEVIER_XML, HTML_SAMPLES, JATS_XML, PDF
from .download_kind import (
    DOCUMENT_KINDS, ELSEVIER_STUB, EMPTY, HTML, PDF as PDF_KIND, PDF_DAMAGED,
    UNKNOWN, XML, download_kind, root_element)

DAMAGED_NOT_IMPLEMENTED = 'Y4Anwky7 damaged PDF not implemented'

# Shortened from skol_dev a37a3389 (2026-12-15): a 187 MB volume whose
# first bytes are missing.  PyMuPDF opens it: 280 pages.
HEADLESS_PDF = (
    b'.1[aid=10327748])>>/Subtype/Link/Border[0 0 0]/Rect[118 238.89 190 '
    b'250.89]>>\nendobj\n159 0 obj\n<</P 1 0 R>>\nendobj\n'
    b'xref\n0 1\n0000000000 65535 f \ntrailer\n<</Size 160/Root 1 0 R>>\n'
    b'startxref\n116\n%%EOF\n'
)

# An Elsevier response that does carry the article (an entitled caller).
ELSEVIER_FULL_TEXT = (
    b'<full-text-retrieval-response '
    b'xmlns="http://www.elsevier.com/xml/svapi/article/dtd">'
    b'<coredata><prism:doi>10.1016/j.myc.2015.01.001</prism:doi></coredata>'
    b'<originalText><xocs:doc><xocs:serial-item><ja:article>'
    b'<ce:sections><ce:para>Basidiomata</ce:para></ce:sections>'
    b'</ja:article></xocs:serial-item></xocs:doc></originalText>'
    b'</full-text-retrieval-response>'
)


def test_document_kinds() -> None:
    assert DOCUMENT_KINDS == {PDF_KIND, XML}


def test_pdf() -> None:
    assert download_kind(PDF) == PDF_KIND


def test_jats() -> None:
    assert download_kind(JATS_XML) == XML


def test_xml_with_byte_order_mark() -> None:
    assert download_kind(b'\xef\xbb\xbf' + JATS_XML) == XML


@pytest.mark.parametrize('name', sorted(HTML_SAMPLES))
def test_html(name: str) -> None:
    assert download_kind(HTML_SAMPLES[name]) == HTML


@pytest.mark.parametrize('content', [b'', b'  \n\t'])
def test_empty(content: bytes) -> None:
    assert download_kind(content) == EMPTY


@pytest.mark.parametrize('content', [
    b'\x89PNG\r\n\x1a\n some image data',
    b'Error 503: service unavailable',
    b'{"error": "not found"}',
])
def test_unknown(content: bytes) -> None:
    assert download_kind(content) == UNKNOWN


def test_elsevier_metadata_stub() -> None:
    """All 1,893 Elsevier files in skol_dev (2026-12-15) are this shape:
    coredata only, about 1.8 KB."""
    assert download_kind(ELSEVIER_XML) == ELSEVIER_STUB


def test_elsevier_full_text_is_xml() -> None:
    assert download_kind(ELSEVIER_FULL_TEXT) == XML


def test_root_element_skips_prolog() -> None:
    content = (b'\xef\xbb\xbf<?xml version="1.0"?>\n<!-- c -->\n'
               b'<!DOCTYPE article [ <!ENTITY x "y"> ]>\n<article/>')
    assert root_element(content) == 'article'


def test_root_element_of_text_is_none() -> None:
    assert root_element(b'hello') is None


@pytest.mark.xfail(strict=True, reason=DAMAGED_NOT_IMPLEMENTED)
def test_pdf_header_after_leading_bytes() -> None:
    """PDF readers accept %PDF anywhere in the first 1024 bytes."""
    assert download_kind(b'\r\n' * 20 + PDF) == PDF_KIND


def test_pdf_header_too_late() -> None:
    assert download_kind(b'x' * 2000 + PDF) == UNKNOWN


@pytest.mark.xfail(strict=True, reason=DAMAGED_NOT_IMPLEMENTED)
def test_headless_pdf() -> None:
    assert download_kind(HEADLESS_PDF) == PDF_DAMAGED


def test_eof_marker_alone_is_not_a_pdf() -> None:
    """%%EOF in text that has no PDF objects is not a damaged PDF."""
    assert download_kind(b'some log output\n%%EOF\n') == UNKNOWN


def test_damaged_pdf_is_not_a_document_kind() -> None:
    assert PDF_DAMAGED not in DOCUMENT_KINDS
