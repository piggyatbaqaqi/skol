"""Tests for ingestors/pdf_kind.py (E6-1a-4).

The PDFs are built with PyMuPDF, one page per case.  Pages are 3 x 4
inches, so an image of 4 x ``ppi`` pixels down the long side covers the
page at ``ppi``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import SourceKind  # noqa: E402
from ingestors.pdf_kind import PdfKind, classify_pdf  # noqa: E402

NOT_YET = pytest.mark.xfail(
    strict=True, reason='E6-1a-4: PDF classification not implemented yet')

WIDTH, HEIGHT = 216.0, 288.0   # points: 3 x 4 inches

PARAGRAPH = ('Pileus convex, 3-5 cm broad, surface dry, '
             'brown at the disc and paler toward the margin.')


def _image(page: pymupdf.Page, ppi: int, share: float = 1.0) -> None:
    """A grey image ``share`` of the page wide, full height, at ``ppi``."""
    rect = pymupdf.Rect(0, 0, WIDTH * share, HEIGHT)
    pixmap = pymupdf.Pixmap(
        pymupdf.csGRAY,
        pymupdf.IRect(0, 0, round(rect.width / 72 * ppi),
                      round(rect.height / 72 * ppi)),
        False)
    pixmap.clear_with(200)
    page.insert_image(rect, pixmap=pixmap)


def _page(doc: pymupdf.Document, ppi: Optional[int] = None,
          share: float = 1.0, visible: str = '', hidden: str = '',
          background_ppi: Optional[int] = None) -> None:
    """One page: an optional low-resolution background image, an
    optional image, then visible and invisible (render mode 3) text."""
    page = doc.new_page(width=WIDTH, height=HEIGHT)
    if background_ppi is not None:
        _image(page, background_ppi)
    if ppi is not None:
        _image(page, ppi, share)
    if hidden:
        page.insert_text((10, 40), hidden, fontsize=6, render_mode=3)
    if visible:
        page.insert_text((10, 60), visible, fontsize=6)


def _pdf(*pages: dict) -> bytes:
    doc = pymupdf.open()
    for spec in pages:
        _page(doc, **spec)
    data: bytes = doc.tobytes()
    doc.close()
    return data


TEXT = dict(visible=PARAGRAPH)
SCAN = dict(ppi=300, hidden=PARAGRAPH)


def _kinds(*pages: dict) -> List[object]:
    kind = classify_pdf(_pdf(*pages))
    return [kind.source_kind, kind.pages, kind.scanned_pages, kind.min_ppi]


# ---------------------------------------------------------------------
# One page
# ---------------------------------------------------------------------

@NOT_YET
def test_text_page_is_born_digital() -> None:
    assert classify_pdf(_pdf(TEXT)) == PdfKind(
        source_kind=SourceKind.BORN_DIGITAL, pages=1, scanned_pages=0,
        min_ppi=None)


@NOT_YET
def test_image_with_hidden_text_is_a_scan() -> None:
    # Internet Archive, mykoweb and Adobe Paper Capture: the OCR layer
    # is invisible over the page image.
    assert classify_pdf(_pdf(SCAN)) == PdfKind(
        source_kind=SourceKind.SCAN, pages=1, scanned_pages=1, min_ppi=300)


@NOT_YET
def test_image_without_text_is_a_scan() -> None:
    assert _kinds(dict(ppi=300)) == [SourceKind.SCAN, 1, 1, 300]


@NOT_YET
def test_image_under_visible_text_is_born_digital() -> None:
    # BHL: its own OCR drawn visibly over a 40 DPI thumbnail.  The text
    # layer is the better text, so the page is read from it.
    assert _kinds(dict(ppi=40, visible=PARAGRAPH)) == [
        SourceKind.BORN_DIGITAL, 1, 0, None]


@NOT_YET
def test_a_stamped_page_number_leaves_a_scan_a_scan() -> None:
    assert _kinds(dict(ppi=300, hidden=PARAGRAPH, visible='12')) == [
        SourceKind.SCAN, 1, 1, 300]


@NOT_YET
def test_a_smaller_image_is_a_figure_not_a_scan() -> None:
    # Half the page wide: below SCAN_COVERAGE.
    assert _kinds(TEXT, dict(ppi=300, share=0.5)) == [
        SourceKind.BORN_DIGITAL, 2, 0, None]


@NOT_YET
def test_page_resolution_is_its_sharpest_image() -> None:
    # Internet Archive layers a low-resolution background under the
    # full-resolution scan.
    assert _kinds(dict(ppi=300, background_ppi=40, hidden=PARAGRAPH)) == [
        SourceKind.SCAN, 1, 1, 300]


# ---------------------------------------------------------------------
# A document
# ---------------------------------------------------------------------

@NOT_YET
def test_cover_sheet_and_one_scanned_page_is_a_scan() -> None:
    # mykoweb's Journal of Mycology: a typed cover sheet, then the scan.
    assert _kinds(TEXT, SCAN) == [SourceKind.SCAN, 2, 1, 300]


@NOT_YET
def test_one_scanned_page_in_three_is_born_digital() -> None:
    # IMA Fungus 2015: an InDesign paper with one page from Paper Capture.
    # min_ppi still reports the scanned page, as evidence.
    assert _kinds(TEXT, SCAN, TEXT) == [SourceKind.BORN_DIGITAL, 3, 1, 300]


@NOT_YET
def test_min_ppi_is_the_lowest_scanned_page() -> None:
    assert _kinds(dict(ppi=300, hidden=PARAGRAPH),
                  dict(ppi=150, hidden=PARAGRAPH),
                  dict(ppi=72, visible=PARAGRAPH)) == [
        SourceKind.SCAN, 3, 2, 150]


@NOT_YET
def test_nothing_to_read() -> None:
    assert _kinds({}, {}) == [None, 2, 0, None]


@NOT_YET
def test_not_a_pdf() -> None:
    with pytest.raises(ValueError, match='PDF'):
        classify_pdf(b'<html>Not found</html>')
