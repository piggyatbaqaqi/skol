"""Reads one Plazi treatment's GG-XML into the document model (GG-2).

Design: docs/plans/gg-xml-target.md §3.1 and §4.  The behaviour is
specified by ``ingestors/gg_reader_test.py``; this is the skeleton.
"""
from __future__ import annotations

from pathlib import Path

from ingestors.document_model import Document, SourceKind
from ingestors.document_reader import ReadContext

READER_NAME = 'gg'
READER_VERSION = '1'


class GgReader:
    """Reads a Plazi treatment's GG-XML (``treatment.xml``) into a
    :class:`~ingestors.document_model.Document`."""

    name = READER_NAME
    version = READER_VERSION
    source_kind = SourceKind.GG_XML

    def read(self, output: Path, context: ReadContext) -> Document:
        """The document for ``context`` from the GG-XML at ``output``."""
        raise NotImplementedError('GG-2')
