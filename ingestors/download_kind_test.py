"""Tests for ingestors/download_kind.py (Trello Y4Anwky7)."""
from __future__ import annotations

import pytest

from .crossref_test import ELSEVIER_XML, HTML_SAMPLES, JATS_XML, PDF
from .download_kind import (
    DOCUMENT_KINDS, ELSEVIER_STUB, EMPTY, HTML, PDF as PDF_KIND, UNKNOWN,
    XML, download_kind, root_element)

NOT_IMPLEMENTED = 'Y4Anwky7 Elsevier stub not implemented'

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


@pytest.mark.xfail(strict=True, reason=NOT_IMPLEMENTED)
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
