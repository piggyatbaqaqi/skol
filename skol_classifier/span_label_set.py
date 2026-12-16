"""Versioned span label sets (E6-1b-3).

Readers store each inline span under the source's own label
(``tp:taxon-name``, ``taxonomicName``); a span label set maps those to
SKOL's span vocabulary (``TaxonName``, ``Institution-code``, …).  It is
its own file with its own digest, apart from the block label set
(``label_set.py``), so the block label set and the models pinned to it
are untouched (operator, 2026-12-16).

A file names, for each span origin, the vocabulary its labels come
from, and for each vocabulary an ordered list of rules: a source label,
optional metadata conditions (``when``), and the SKOL label.  The first
rule that matches wins; a span no rule matches has no SKOL label
(None), so a consumer can tell a mapping from a pass-through.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
        return label == self.source and all(
            metadata.get(key) == value for key, value in self.when)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'SpanRule':
        source = data.get('source')
        label = data.get('label')
        if not isinstance(source, str) or not source:
            raise ValueError(f'a span rule needs a source: {data!r}')
        if not isinstance(label, str) or not label:
            raise ValueError(f'span rule {source!r} needs a label')
        when = data.get('when') or {}
        if not isinstance(when, Mapping) or not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in when.items()):
            raise ValueError(
                f'span rule {source!r}: when must map strings to strings')
        return cls(source=source, label=label,
                   when=tuple(sorted(when.items())))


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
        """Build and check a set; ValueError names what is wrong.  The
        digest is sha256 over the canonical JSON of all of ``data``."""
        vocabularies: Dict[str, Tuple[SpanRule, ...]] = {}
        for name, rules in dict(data.get('vocabularies') or {}).items():
            if not isinstance(rules, list):
                raise ValueError(f'vocabulary {name!r} must be a list')
            vocabularies[name] = tuple(
                SpanRule.from_dict(rule) for rule in rules)
        origins = dict(data.get('origins') or {})
        for origin, vocabulary in origins.items():
            if vocabulary not in vocabularies:
                raise ValueError(
                    f'origin {origin!r} names no vocabulary: {vocabulary!r}')
        canonical = json.dumps(data, sort_keys=True, separators=(',', ':'),
                               ensure_ascii=False)
        return cls(
            version=str(data.get('version', '')),
            date=str(data.get('date', '')),
            origins=origins,
            vocabularies=vocabularies,
            digest=hashlib.sha256(canonical.encode('utf-8')).hexdigest())

    def label_for(self, span: InlineSpan) -> Optional[str]:
        """The span's SKOL label, or None when nothing maps it."""
        vocabulary = self.origins.get(span.origin)
        if vocabulary is None:
            return None
        metadata = dict(span.metadata)
        for rule in self.vocabularies[vocabulary]:
            if rule.matches(span.label, metadata):
                return rule.label
        return None


def available_span_label_sets() -> List[str]:
    """The shipped versions, by file name."""
    return sorted(path.stem for path in SPAN_LABEL_SET_DIR.glob('*.json'))


def load_span_label_set(version: str) -> SpanLabelSet:
    """Load a shipped version; KeyError names those available."""
    path = SPAN_LABEL_SET_DIR / f'{version}.json'
    if not path.is_file():
        raise KeyError(f'no span label set {version!r}; available: '
                       f'{available_span_label_sets()}')
    return SpanLabelSet.from_dict(json.loads(path.read_text('utf-8')))
