"""Tests for PDFSectionExtractor.pdf_to_text()."""
import io
from unittest.mock import MagicMock, patch

import pytest

try:
    import pymupdf  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not PYMUPDF_AVAILABLE, reason="PyMuPDF not installed"
)


def _make_pdf(page_text: str = "Hello world") -> bytes:
    """Return bytes of a minimal single-page PDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), page_text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pdf_lines(lines: list[str]) -> bytes:
    """Return bytes of a one-page PDF with each string on its own line."""
    doc = pymupdf.open()
    page = doc.new_page()
    for n, line in enumerate(lines):
        page.insert_text((72, 72 + 14 * n), line, fontsize=11)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def extractor():
    """PDFSectionExtractor with CouchDB connection mocked out."""
    with patch("couchdb.Server", return_value=MagicMock()):
        from pdf_section_extractor import PDFSectionExtractor
        return PDFSectionExtractor(verbosity=0)


class TestPdfToText:
    def test_returns_string(self, extractor):
        pdf = _make_pdf("Sample text")
        result = extractor.pdf_to_text(pdf)
        assert isinstance(result, str)

    def test_contains_page_marker(self, extractor):
        pdf = _make_pdf("Content here")
        result = extractor.pdf_to_text(pdf)
        assert "--- PDF Page 1" in result

    def test_contains_extracted_text(self, extractor):
        pdf = _make_pdf("Distinctive phrase xyz")
        result = extractor.pdf_to_text(pdf)
        assert "Distinctive phrase xyz" in result

    def test_get_label_returns_empty_falls_back_to_page_number(self, extractor):
        pdf = _make_pdf("Page label test")
        with patch("pymupdf.Page.get_label", return_value=""):
            result = extractor.pdf_to_text(pdf)
        # Should fall back to "1" when get_label returns ""
        assert "Label 1" in result

    def test_get_label_assertion_error_falls_back(self, extractor):
        pdf = _make_pdf("Broken label test")
        with patch("pymupdf.Page.get_label", side_effect=AssertionError("m_internal")):
            result = extractor.pdf_to_text(pdf)
        # Should not crash; page marker should use numeric fallback
        assert "--- PDF Page 1 Label 1 ---" in result

    def test_get_label_assertion_error_prints_warning_at_verbosity_1(self):
        with patch("couchdb.Server", return_value=MagicMock()):
            from pdf_section_extractor import PDFSectionExtractor
            ext = PDFSectionExtractor(verbosity=1)
        pdf = _make_pdf("Warning test")
        with patch("pymupdf.Page.get_label", side_effect=AssertionError("m_internal")):
            printed: list = []
            with patch("builtins.print", side_effect=lambda *a, **kw: printed.append(str(a))):
                ext.pdf_to_text(pdf)
            assert any("Warning" in s or "get_label" in s for s in printed)

    def test_get_label_exception_falls_back(self, extractor):
        """Any unexpected exception from get_label() is also caught."""
        pdf = _make_pdf("Exception test")
        with patch("pymupdf.Page.get_label", side_effect=RuntimeError("unexpected")):
            result = extractor.pdf_to_text(pdf)
        assert "--- PDF Page 1 Label 1 ---" in result


def test_import_prints_no_fitz_deprecation() -> None:
    """PyMuPDF prints (not warns) a deprecation for ``import fitz``, on
    stdout, so the check runs a fresh interpreter and reads its
    output."""
    import subprocess
    import sys
    from pathlib import Path

    result = subprocess.run(
        [sys.executable, '-c', 'import pdf_section_extractor'],
        cwd=Path(__file__).resolve().parent, capture_output=True,
        text=True, check=True)
    assert 'fitz' not in result.stdout + result.stderr


class TestLineEndHyphens:
    """article.txt keeps line-end hyphens and line breaks exactly as
    PyMuPDF 1.x wrote them; 2.x's TEXT_DEHYPHENATE would join the lines
    and delete real hyphens (plano-depressed, 3-septate)."""

    LINES = ['Pileus plano-', 'depressed, hyphae 3-', 'septate, Castañeda-',
             'Ruiz 1996, a compli-', 'cated case.']

    @pytest.mark.parametrize('kept', ['plano-\ndepressed', '3-\nseptate',
                                      'Castañeda-\nRuiz', 'compli-\ncated'])
    def test_line_end_hyphen_and_break_kept(self, extractor, kept):
        text = extractor.pdf_to_text(_make_pdf_lines(self.LINES))
        assert kept in text

    def test_one_line_per_printed_line(self, extractor):
        text = extractor.pdf_to_text(_make_pdf_lines(self.LINES))
        body = text.split('---\n', 1)[1]
        assert body.splitlines() == self.LINES
