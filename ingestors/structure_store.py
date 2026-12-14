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
"""
from __future__ import annotations

import enum
import json
from typing import Any, Dict, Mapping, Optional

from ingestors.document_model import Document, SourceKind
from ingestors.pdf_kind import PdfKind

DOCUMENTS_DB = 'skol_exp_experiment6_00_00_documents'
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


_RAW = {Route.DOCLING: 'docling.json', Route.OLMOCR: 'olmocr.json'}


def route_for(kind: PdfKind) -> Route:
    """The engine route for a classified PDF."""
    if kind.source_kind is SourceKind.SCAN:
        return Route.OLMOCR
    if kind.source_kind is None:
        return Route.EMPTY
    return Route.DOCLING


def raw_attachment(route: Route) -> str:
    """The attachment name of an engine route's raw output.

    Raises:
        ValueError: For a route that runs no engine.
    """
    if route not in _RAW:
        raise ValueError(f'route {route.value} runs no engine')
    return _RAW[route]


def kind_of(record: Mapping[str, Any]) -> Optional[PdfKind]:
    """The classification stored in ``record``; None when the PDF was
    never classified (a JATS document, or a PDF that couldn't be
    read)."""
    if record.get('pages') is None:
        return None
    source = record.get('source_kind')
    return PdfKind(
        source_kind=SourceKind(source) if source else None,
        pages=record['pages'], scanned_pages=record['scanned_pages'],
        min_ppi=record.get('min_ppi'))


def plan(record: Optional[Mapping[str, Any]], pdf_digest: str,
         reader_name: Optional[str], reader_version: Optional[str],
         force: bool = False) -> Action:
    """What to do, given the stored ``record`` (None when there is none)
    and the current digest of the PDF attachment.  ``reader_name`` and
    ``reader_version`` are the current reader's for the record's route;
    None for routes without a reader."""
    if record is None or force or record.get('pdf_digest') != pdf_digest:
        return Action.RUN
    route = Route(record['route'])
    if route in (Route.JATS, Route.EMPTY):
        return Action.SKIP
    if route is Route.ERROR:
        return Action.RUN
    attachments = record.get('_attachments') or {}
    provenance = record.get('provenance')
    if (raw_attachment(route) not in attachments
            or DOCUMENT_ATTACHMENT not in attachments or not provenance):
        return Action.RUN
    if (provenance.get('reader'), provenance.get('reader_version')) != (
            reader_name, reader_version):
        return Action.REREAD
    return Action.SKIP


def plan_jats(record: Optional[Mapping[str, Any]], xml_digest: str,
              reader_name: str, reader_version: str,
              force: bool = False) -> Action:
    """What to do with a JATS document, given its stored ``record`` (None
    when there is none) and the current digest of its ``article.xml``.

    No raw output is stored for JATS, so there is no REREAD: a new
    reader name or version reads the XML again.  A failed read is
    retried every run.
    """
    if (record is None or force
            or record.get('xml_digest') != xml_digest
            or record.get('route') != Route.JATS.value):
        return Action.RUN
    attachments = record.get('_attachments') or {}
    provenance = record.get('provenance')
    if DOCUMENT_ATTACHMENT not in attachments or not provenance:
        return Action.RUN
    if (provenance.get('reader'), provenance.get('reader_version')) != (
            reader_name, reader_version):
        return Action.RUN
    return Action.SKIP


def save_outcome(db: Any, ingest_id: str, *, ingest_db: str,
                 pdf_digest: Optional[str], route: Route,
                 recorded_at: str,
                 xml_digest: Optional[str] = None,
                 xml_format: Optional[str] = None,
                 kind: Optional[PdfKind] = None,
                 document: Optional[Document] = None,
                 raw: Optional[bytes] = None,
                 error: Optional[str] = None) -> None:
    """Write the record for ``ingest_id``, replacing any earlier one and
    its attachments.

    An engine route's result needs both ``document`` and ``raw``; a
    record from the classify pass has neither.  A JATS read stores only
    ``document``: the XML stays in the ingest database, and
    ``xml_digest`` and ``xml_format`` say which XML was read.  Without
    ``kind`` the earlier record's classification is kept, so a failed
    engine run still says which engine the document needs.

    Raises:
        ValueError: When only one of ``document`` and ``raw`` is given
            for an engine route, or ``raw`` for the JATS route.
    """
    if route is Route.JATS:
        if raw is not None:
            raise ValueError(f'{ingest_id}: the jats route stores no raw '
                             'output')
    elif (document is None) != (raw is None):
        missing = 'raw output' if raw is None else 'document'
        raise ValueError(f'{ingest_id}: a read needs its {missing} too')
    current = db.get(ingest_id)
    if kind is None and current is not None and route is not Route.JATS:
        kind = kind_of(current)
    record: Dict[str, Any] = {
        '_id': ingest_id,
        'ingest_db': ingest_db,
        'pdf_digest': pdf_digest,
        'xml_digest': xml_digest,
        'xml_format': xml_format,
        'route': route.value,
        'recorded_at': recorded_at,
        'source_kind': (kind.source_kind.value
                        if kind is not None and kind.source_kind else None),
        'pages': kind.pages if kind is not None else None,
        'scanned_pages': kind.scanned_pages if kind is not None else None,
        'min_ppi': kind.min_ppi if kind is not None else None,
        'error': error,
        'provenance': (document.to_dict()['provenance']
                       if document is not None else None),
    }
    if current is not None:
        record['_rev'] = current['_rev']
    # Saved without attachment stubs, CouchDB drops the old attachments.
    db.save(record)
    if document is not None:
        db.put_attachment(record, json.dumps(document.to_dict()),
                          DOCUMENT_ATTACHMENT, 'application/json')
    if raw is not None:
        db.put_attachment(record, raw, raw_attachment(route),
                          'application/json')


def _attachment(db: Any, ingest_id: str, name: str) -> Optional[bytes]:
    blob = db.get_attachment(ingest_id, name)
    if blob is None:
        return None
    data: bytes = blob.read()
    return data


def load_document(db: Any, ingest_id: str) -> Optional[Document]:
    """The stored document model; None when there is none."""
    data = _attachment(db, ingest_id, DOCUMENT_ATTACHMENT)
    return None if data is None else Document.from_dict(json.loads(data))


def load_raw(db: Any, ingest_id: str) -> Optional[bytes]:
    """The stored raw engine output; None when there is none."""
    record = db.get(ingest_id)
    if record is None:
        return None
    for name in _RAW.values():
        if name in (record.get('_attachments') or {}):
            return _attachment(db, ingest_id, name)
    return None
