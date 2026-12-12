"""Where structure OCR keeps its results (E6-1a-4).

One record per ingest document in :data:`DOCUMENTS_DB`, under the
ingest document's id (operator, 2026-12-11).  The ingest database is
only read, and ``article.txt`` is untouched until E6-8 (plan §8.5).
The design and the runs: docs/plans/structure-ocr-runs.md.

A record's fields are queryable: the ingest database it came from, the
PDF's CouchDB attachment digest (so a re-run spots an unchanged PDF
without downloading it), the route taken, the classification evidence
(pages, scanned pages, lowest scan resolution), the time and, once
read, the document model's provenance.  Its attachments are the model
(:data:`DOCUMENT_ATTACHMENT`) and the engine's raw output
(:func:`raw_attachment`), so a new reader version re-reads without
OCR.

Skeleton: tests in structure_store_test.py.
"""
from __future__ import annotations

import enum
from typing import Any, Mapping, Optional

from ingestors.document_model import Document
from ingestors.pdf_kind import PdfKind

DOCUMENTS_DB = 'skol_exp_experiment6_documents'
DOCUMENT_ATTACHMENT = 'document.json'


class Route(str, enum.Enum):
    """What happened to a document."""

    DOCLING = 'docling'   # born digital
    OLMOCR = 'olmocr'     # a scan
    JATS = 'jats'         # left for the JATS reader (E6-1b)
    EMPTY = 'empty'       # nothing to read
    ERROR = 'error'       # classification or the engine failed


class Action(str, enum.Enum):
    """What to do with a document on this run."""

    RUN = 'run'         # classify, run the engine, read
    REREAD = 'reread'   # read the stored raw output again
    SKIP = 'skip'


def route_for(kind: PdfKind) -> Route:
    """The engine route for a classified PDF."""
    raise NotImplementedError


def raw_attachment(route: Route) -> str:
    """The attachment name of an engine route's raw output.

    Raises:
        ValueError: For a route that runs no engine.
    """
    raise NotImplementedError


def plan(record: Optional[Mapping[str, Any]], pdf_digest: str,
         reader_name: Optional[str], reader_version: Optional[str],
         force: bool = False) -> Action:
    """What to do, given the stored ``record`` (None when there is none)
    and the current digest of the PDF attachment.  ``reader_name`` and
    ``reader_version`` are the current reader's for the record's route;
    None for routes without a reader."""
    raise NotImplementedError


def save_outcome(db: Any, ingest_id: str, *, ingest_db: str,
                 pdf_digest: str, route: Route, recorded_at: str,
                 kind: Optional[PdfKind] = None,
                 document: Optional[Document] = None,
                 raw: Optional[bytes] = None,
                 error: Optional[str] = None) -> None:
    """Write the record for ``ingest_id``, replacing any earlier one and
    its attachments."""
    raise NotImplementedError


def load_document(db: Any, ingest_id: str) -> Optional[Document]:
    """The stored document model; None when there is none."""
    raise NotImplementedError


def load_raw(db: Any, ingest_id: str) -> Optional[bytes]:
    """The stored raw engine output; None when there is none."""
    raise NotImplementedError
