"""Reads JATS and TaxPub XML into the document model (E6-1b).

Design: docs/plans/jats-reader.md.  Skeleton only: :meth:`JatsReader.read`
comes with the implementation.
"""
from __future__ import annotations

from pathlib import Path

from ingestors.document_model import Document, SourceKind
from ingestors.document_reader import ReadContext


class JatsReader:
    """Reads an ``article.xml`` in a JATS-family format (plain JATS or
    TaxPub) into a :class:`~ingestors.document_model.Document`."""

    name = 'jats'
    version = '1'
    source_kind = SourceKind.JATS

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document for ``context`` from the XML at ``output``."""
        raise NotImplementedError('JatsReader.read (E6-1b)')
