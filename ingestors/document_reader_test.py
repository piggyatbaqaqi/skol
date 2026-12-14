"""Tests for ingestors/document_reader.py (E6-1a-3)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.docling_reader import DoclingReader  # noqa: E402
from ingestors.document_model import SourceKind  # noqa: E402
from ingestors.document_reader import (  # noqa: E402
    DocumentReader,
    ReadContext,
)
from ingestors.jats_reader import JatsReader  # noqa: E402
from ingestors.olmocr_reader import OlmocrReader  # noqa: E402


def _context(**kw: object) -> ReadContext:
    args: dict = dict(doc_id='doc-1', source_pdf=Path('paper.pdf'),
                      recorded_at='2026-12-11T00:00:00+00:00')
    args.update(kw)
    return ReadContext(**args)


def test_context_defaults() -> None:
    context = _context()
    assert context.engine_version is None
    assert context.languages == ()
    assert context.min_ppi is None


def test_context_needs_a_doc_id() -> None:
    with pytest.raises(ValueError, match='doc_id'):
        _context(doc_id='')


def test_context_needs_a_recorded_time() -> None:
    with pytest.raises(ValueError, match='recorded_at'):
        _context(recorded_at='')


def test_context_without_a_pdf() -> None:
    # A JATS document may have no PDF (E6-1b store integration).  None
    # is stated, not defaulted: a caller says there is no PDF.
    assert _context(source_pdf=None).source_pdf is None


@pytest.mark.parametrize('bad', [0, -150])
def test_context_min_ppi_is_positive(bad: int) -> None:
    with pytest.raises(ValueError, match='min_ppi'):
        _context(min_ppi=bad)


# mypy checks that each reader conforms, through this annotation.
READERS: Tuple[DocumentReader, ...] = (
    DoclingReader(), OlmocrReader(), JatsReader())


@pytest.mark.parametrize('reader, kind', zip(
    READERS, (SourceKind.BORN_DIGITAL, SourceKind.SCAN, SourceKind.JATS)))
def test_readers_meet_the_protocol(reader: DocumentReader,
                                   kind: SourceKind) -> None:
    assert isinstance(reader, DocumentReader)
    assert reader.source_kind is kind
    assert reader.name and reader.version
