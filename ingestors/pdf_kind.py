"""Is a PDF born digital or a scan?  Routing for structural OCR (E6-1a-4).

Born-digital PDFs go to Docling and scans to olmOCR (docs/structure_ocr.md
§6, decided 2026-12-11).  The PDF says which by how it draws each page:

* A page is **scanned** when an image covers most of it
  (:data:`SCAN_COVERAGE`) and almost none of its text is visible
  (:data:`MAX_VISIBLE_CHARS`): either it has no text, or its text is an
  invisible OCR layer (render mode 3).  That hidden text is what olmOCR
  replaces.
* A page whose text is visible is read from its text layer, even over a
  page-sized image.  BHL PDFs draw BHL's own OCR, made from the
  full-resolution scans, over 40 DPI thumbnails; that text is better than
  anything OCR of the thumbnail could give.
* A document is a scan when at least half its pages are scanned
  (:data:`SCAN_SHARE`); a mykoweb cover sheet before a one-page scan
  makes exactly half.

A 400-document sample of skol_dev (2026-12-11) split 351 with no scanned
page and 47 with at least half; the 2 between were born-digital papers
with one scanned page.
"""
from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import pymupdf

from ingestors.document_model import SourceKind

# A page-sized image covers at least this share of the page.
SCAN_COVERAGE = 0.75
# A scanned page shows fewer visible characters than this (a stamped
# page number, a library mark).
MAX_VISIBLE_CHARS = 20
# A scan has at least this share of scanned pages.
SCAN_SHARE = 0.5


@dataclasses.dataclass(frozen=True)
class PdfKind:
    """What a PDF is, and the evidence.

    ``source_kind`` is None when there is nothing to read: no page has
    text or a page-sized image.  ``min_ppi`` is the lowest resolution
    of the scanned pages' images (the sharpest image on each page, as
    Internet Archive PDFs layer a low-resolution background under the
    full-resolution scan); None when no page is scanned.
    """

    source_kind: Optional[SourceKind]
    pages: int
    scanned_pages: int
    min_ppi: Optional[int]


def _page_ppi(page: pymupdf.Page) -> Optional[float]:
    """The resolution of the page's sharpest page-sized image; None
    when no image covers :data:`SCAN_COVERAGE` of the page."""
    area = page.rect.width * page.rect.height
    if not area:
        return None
    best: Optional[float] = None
    for info in page.get_image_info():
        rect = pymupdf.Rect(info['bbox'])
        if rect.width * rect.height / area < SCAN_COVERAGE:
            continue
        # Along the longer side, so a rotated image still compares
        # pixels with the matching length.
        inches = max(rect.width, rect.height) / 72
        if not inches:
            continue
        ppi = max(info['width'], info['height']) / inches
        best = ppi if best is None else max(best, ppi)
    return best


def _text_chars(page: pymupdf.Page) -> Tuple[int, int]:
    """Visible and invisible (render mode 3, or fully transparent)
    characters on the page."""
    visible = hidden = 0
    for trace in page.get_texttrace():
        count = len(trace['chars'])
        if trace['type'] == 3 or trace.get('opacity', 1) == 0:
            hidden += count
        else:
            visible += count
    return visible, hidden


def classify_pdf(pdf: bytes) -> PdfKind:
    """The kind of the PDF ``pdf``.

    Raises:
        ValueError: When ``pdf`` can't be opened as a PDF.
    """
    try:
        doc = pymupdf.open(stream=pdf, filetype='pdf')
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError(f'not a readable PDF: {error}') from error
    if not doc.is_pdf:
        # PyMuPDF sniffs the bytes: an HTML error page saved as
        # article.pdf opens as HTML.
        found = doc.metadata.get('format') if doc.metadata else None
        doc.close()
        raise ValueError(f'not a PDF: the bytes read as {found or "unknown"}')
    scanned_ppis: List[float] = []
    readable = False
    with doc:
        pages = doc.page_count
        for number in range(pages):
            page = doc[number]
            ppi = _page_ppi(page)
            visible, hidden = _text_chars(page)
            if ppi is not None and visible < MAX_VISIBLE_CHARS:
                scanned_ppis.append(ppi)
                readable = True
            elif visible + hidden:
                readable = True
    scanned = len(scanned_ppis)
    if not readable:
        kind: Optional[SourceKind] = None
    elif pages and scanned >= SCAN_SHARE * pages:
        kind = SourceKind.SCAN
    else:
        kind = SourceKind.BORN_DIGITAL
    return PdfKind(
        source_kind=kind, pages=pages, scanned_pages=scanned,
        min_ppi=round(min(scanned_ppis)) if scanned_ppis else None)
