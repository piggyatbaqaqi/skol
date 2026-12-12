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

Skeleton: tests in pdf_kind_test.py.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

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


def classify_pdf(pdf: bytes) -> PdfKind:
    """The kind of the PDF ``pdf``.

    Raises:
        ValueError: When ``pdf`` can't be opened as a PDF.
    """
    raise NotImplementedError
