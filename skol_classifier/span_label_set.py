"""Versioned span label sets (E6-1b-3).

Readers store each inline span under the source's own label
(``tp:taxon-name``, ``taxonomicName``); a span label set maps those to
SKOL's span vocabulary (``TaxonName``, ``Institution-code``, …).  It is
its own file with its own digest, apart from the block label set
(``label_set.py``), so the block label set and the models pinned to it
are untouched (operator, 2026-12-16).  The behaviour is specified by
``span_label_set_test.py``; this is the skeleton.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

from ingestors.document_model import InlineSpan

SPAN_LABEL_SET_DIR = Path(__file__).resolve().parent / 'span_label_sets'


@dataclasses.dataclass(frozen=True)
class SpanRule:
    """Maps a source label, when its metadata has every ``when`` pair,
    to a SKOL label."""

    source: str
    label: str
    when: Tuple[Tuple[str, str], ...] = ()

    def matches(self, label: str, metadata: Mapping[str, str]) -> bool:
        raise NotImplementedError('E6-1b-3')


@dataclasses.dataclass(frozen=True)
class SpanLabelSet:
    """One version of the span label set."""

    version: str
    date: str
    origins: Mapping[str, str]
    vocabularies: Mapping[str, Tuple[SpanRule, ...]]
    digest: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'SpanLabelSet':
        raise NotImplementedError('E6-1b-3')

    def label_for(self, span: InlineSpan) -> Optional[str]:
        raise NotImplementedError('E6-1b-3')


def available_span_label_sets() -> List[str]:
    raise NotImplementedError('E6-1b-3')


def load_span_label_set(version: str) -> SpanLabelSet:
    raise NotImplementedError('E6-1b-3')
