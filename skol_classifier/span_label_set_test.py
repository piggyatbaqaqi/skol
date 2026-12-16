"""Tests for skol_classifier/span_label_set.py (E6-1b-3).

Readers store each span under the source's own label; a versioned span
label set maps it to SKOL's vocabulary (operator, 2026-12-16;
docs/plans/gg-xml-target.md §2.3).  The span label set is its own file
with its own digest, apart from the block label set, so v4.json and the
models pinned to its digest are untouched.

v6 must reproduce every label JATS reader version 2 gave, so moving
the reader to source labels changes nothing a consumer sees through v6.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import InlineSpan  # noqa: E402
from ingestors.jats_reader import CITATION_PARTS  # noqa: E402
from skol_classifier.span_label_set import (  # noqa: E402
    SPAN_LABEL_SET_DIR,
    SpanLabelSet,
    SpanRule,
    available_span_label_sets,
    load_span_label_set,
)

XFAIL = pytest.mark.xfail(strict=True, reason='E6-1b-3: not yet')


def _span(label: str, origin: str,
          metadata: Optional[Dict[str, str]] = None) -> InlineSpan:
    return InlineSpan(start=0, end=1, label=label, origin=origin,
                      metadata=tuple((metadata or {}).items()))


SMALL: Dict[str, Any] = {
    'version': 'test',
    'date': '2026-12-16',
    'description': 'A small set for the tests.',
    'origins': {'taxpub': 'jats', 'jats': 'jats', 'plazi-curated': 'gg'},
    'vocabularies': {
        'jats': [
            {'source': 'tp:taxon-name', 'label': 'TaxonName'},
            {'source': 'ext-link', 'when': {'ext-link-type': 'gen'},
             'label': 'GenBank'},
            {'source': 'ext-link', 'label': 'link'},
        ],
        'gg': [
            {'source': 'taxonomicName', 'label': 'TaxonName'},
        ],
    },
}


# --- the rules --------------------------------------------------------

@XFAIL
def test_a_rule_matches_its_source_label() -> None:
    rule = SpanRule(source='tp:taxon-name', label='TaxonName')
    assert rule.matches('tp:taxon-name', {})
    assert not rule.matches('taxonomicName', {})


@XFAIL
def test_a_rule_with_conditions_needs_every_one() -> None:
    rule = SpanRule(source='named-content', label='Institution-code',
                    when=(('content-type', 'dwc:institutionCode'),))
    assert rule.matches('named-content',
                        {'content-type': 'dwc:institutionCode', 'x': 'y'})
    assert not rule.matches('named-content',
                            {'content-type': 'dwc:collectionCode'})
    assert not rule.matches('named-content', {})


# --- a set built from its data ----------------------------------------

@XFAIL
def test_label_for_uses_the_origins_vocabulary() -> None:
    labels = SpanLabelSet.from_dict(SMALL)
    assert labels.label_for(_span('tp:taxon-name', 'taxpub')) == 'TaxonName'
    assert labels.label_for(_span('taxonomicName', 'plazi-curated')) == (
        'TaxonName')
    # Each vocabulary is its own: a GG name under a JATS origin is not
    # mapped.
    assert labels.label_for(_span('taxonomicName', 'jats')) is None


@XFAIL
def test_the_first_matching_rule_wins() -> None:
    labels = SpanLabelSet.from_dict(SMALL)
    assert labels.label_for(_span(
        'ext-link', 'jats', {'ext-link-type': 'gen'})) == 'GenBank'
    assert labels.label_for(_span(
        'ext-link', 'jats', {'ext-link-type': 'uri'})) == 'link'


@XFAIL
def test_unmapped_labels_and_unknown_origins_give_none() -> None:
    """None means "no SKOL label" (operator, 2026-12-16), so a consumer
    can tell a mapping from a pass-through."""
    labels = SpanLabelSet.from_dict(SMALL)
    assert labels.label_for(_span('xref', 'jats')) is None
    assert labels.label_for(_span('tp:taxon-name', 'ocr-layout')) is None


@XFAIL
def test_the_digest_covers_the_whole_file() -> None:
    canonical = json.dumps(SMALL, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False)
    expected = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    assert SpanLabelSet.from_dict(SMALL).digest == expected
    changed = json.loads(json.dumps(SMALL))
    changed['vocabularies']['gg'].append(
        {'source': 'emphasis', 'label': 'italic'})
    assert SpanLabelSet.from_dict(changed).digest != expected


@XFAIL
def test_an_origin_must_name_a_vocabulary() -> None:
    bad = json.loads(json.dumps(SMALL))
    bad['origins']['ocr-layout'] = 'ocr'
    with pytest.raises(ValueError, match='ocr'):
        SpanLabelSet.from_dict(bad)


@XFAIL
def test_a_rule_needs_a_source_and_a_label() -> None:
    bad = json.loads(json.dumps(SMALL))
    bad['vocabularies']['gg'].append({'source': 'quantity'})
    with pytest.raises(ValueError, match='quantity'):
        SpanLabelSet.from_dict(bad)


# --- the shipped files ------------------------------------------------

@XFAIL
def test_v6_is_shipped() -> None:
    assert 'v6' in available_span_label_sets()
    assert (SPAN_LABEL_SET_DIR / 'v6.json').is_file()


@XFAIL
def test_loading_names_the_version() -> None:
    v6 = load_span_label_set('v6')
    assert v6.version == 'v6'
    raw = json.loads((SPAN_LABEL_SET_DIR / 'v6.json').read_text('utf-8'))
    assert v6.digest == SpanLabelSet.from_dict(raw).digest


@XFAIL
def test_an_unknown_version_names_those_available() -> None:
    with pytest.raises(KeyError, match='v6'):
        load_span_label_set('v99')


@XFAIL
def test_v6_vocabularies_by_origin() -> None:
    v6 = load_span_label_set('v6')
    assert dict(v6.origins) == {
        'taxpub': 'jats', 'jats': 'jats',
        'plazi-curated': 'gg', 'plazi-pensoft': 'gg'}


# Every label JATS reader version 2 gave, from its source element and
# attributes: (source label, metadata, the version 2 label).
JATS_V2 = [
    ('tp:taxon-name', {}, 'TaxonName'),
    ('tp:taxon-name-part', {'rank': 'genus'}, 'TaxonName-part'),
    ('tp:taxon-authority', {}, 'TaxonAuthority'),
    ('tp:taxon-status', {}, 'TaxonStatus'),
    ('italic', {}, 'italic'),
    ('bold', {}, 'bold'),
    ('sup', {}, 'superscript'),
    ('sub', {}, 'subscript'),
    ('ext-link', {'ext-link-type': 'gen'}, 'GenBank'),
    ('ext-link', {'ext-link-type': 'doi'}, 'DOI'),
    ('ext-link', {'ext-link-type': 'uri'}, 'link'),
    ('ext-link', {}, 'link'),
    ('xref', {'ref-type': 'bibr'}, 'xref'),
    ('named-content', {'content-type': 'dwc:institutional_code'},
     'Institution-code'),
    ('named-content', {'content-type': 'dwc:institutionCode'},
     'Institution-code'),
    ('named-content', {'content-type': 'dwc:collectionCode'},
     'Collection-code'),
    ('named-content', {'content-type': 'institution'}, 'Institution'),
    ('named-content', {'content-type': 'dwc:verbatimCoordinates'},
     'named-content'),
    ('named-content', {}, 'named-content'),
    ('abbrev', {'content-type': 'institution'}, 'Institution-code'),
    ('abbrev', {'title': 'Maximum-Likelihood'}, 'abbrev'),
    ('pub-id', {'pub-id-type': 'doi'}, 'DOI'),
    ('pub-id', {'pub-id-type': 'pmid'}, 'pub-id'),
] + [(part, {}, part) for part in sorted(CITATION_PARTS - {'pub-id'})]


@XFAIL
@pytest.mark.parametrize('origin', ['jats', 'taxpub'])
@pytest.mark.parametrize('source,metadata,expected', JATS_V2,
                         ids=[f'{s}-{e}' for s, _m, e in JATS_V2])
def test_v6_reproduces_jats_reader_version_2(
        origin: str, source: str, metadata: Dict[str, str],
        expected: str) -> None:
    v6 = load_span_label_set('v6')
    assert v6.label_for(_span(source, origin, metadata)) == expected


@XFAIL
@pytest.mark.parametrize('origin', ['plazi-curated', 'plazi-pensoft'])
@pytest.mark.parametrize('source,expected', [
    ('taxonomicName', 'TaxonName'),
    ('italic', 'italic'),
    ('bold', 'bold'),
])
def test_v6_maps_the_obvious_gg_names(
        origin: str, source: str, expected: str) -> None:
    """The rest of GG waits for GG-3a's table."""
    v6 = load_span_label_set('v6')
    assert v6.label_for(_span(source, origin)) == expected
