"""The interface every reader into the document model meets (E6-1a-3).

A reader turns one tool's output for one source document into a
:class:`~ingestors.document_model.Document`.  Readers share no code, so
the interface is a :class:`typing.Protocol`: a class conforms by
having the members, and mypy checks that statically.  A plugin registry
can hold anything that conforms; an abstract base class can still be
added later for shared code, and its subclasses would conform too.

What a reader is told rather than works out is in :class:`ReadContext`
(decided 2026-12-11): ingest (E6-1a-4) supplies it.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional, Protocol, Tuple, runtime_checkable

from ingestors.document_model import Document, SourceKind


@dataclasses.dataclass(frozen=True)
class ReadContext:
    """Facts about a document that its tool output doesn't carry.

    ``doc_id`` names the document; ``source_pdf`` is the PDF the tool
    read (olmOCR's results file is matched by its file name), or None
    when the reader takes no PDF (JATS XML, which may have none);
    ``recorded_at`` is an ISO 8601 time; ``engine_version`` is the
    tool's version when its output doesn't state it (Docling's);
    ``languages`` are the languages the tool was configured with;
    ``min_ppi`` is the lowest page-image resolution, for a scan.
    """

    doc_id: str
    source_pdf: Optional[Path]
    recorded_at: str
    engine_version: Optional[str] = None
    languages: Tuple[str, ...] = ()
    min_ppi: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise ValueError('a read context needs a doc_id')
        if not self.recorded_at:
            raise ValueError('a read context needs a recorded_at time')
        if self.min_ppi is not None and self.min_ppi <= 0:
            raise ValueError(
                f'min_ppi must be positive, got {self.min_ppi!r}')


@runtime_checkable
class DocumentReader(Protocol):
    """Reads one tool's output into the document model.

    ``name`` and ``version`` are recorded as the provenance's reader
    and reader version; ``source_kind`` is the kind of document the
    reader handles.
    """

    name: str
    version: str
    source_kind: SourceKind

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document for ``context`` from the tool output at
        ``output``."""
        ...
