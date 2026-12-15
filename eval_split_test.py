"""Tests for eval_split.py (E6-eval-1, docs/plans/e6-eval-split.md)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'bin'))

from eval_split import (  # noqa: E402
    BUCKETS,
    DEV_BELOW,
    SALT,
    SPLIT_VERSION,
    TEST_BELOW,
    Split,
    bucket,
    normalize_doi,
    split_for,
    split_of_bucket,
)
from structure_ocr import shard_of  # noqa: E402

# Strict: E6-eval-1 is not implemented yet; remove once it is.
_XFAIL_SPLIT = pytest.mark.xfail(
    strict=True, reason='E6-eval-1 split not yet implemented')


# --- the version -------------------------------------------------------

def test_version_constants() -> None:
    # Changing any of these is a new SPLIT_VERSION
    # (docs/plans/e6-eval-split.md §3).
    assert (SPLIT_VERSION, SALT, TEST_BELOW, DEV_BELOW, BUCKETS) == (
        'split-1', 'skol-e6-eval-split-1', 15, 25, 100)


# --- normalizing DOIs ---------------------------------------------------
# Forms seen in skol_dev on 2026-12-14: plain (41,464), uppercase
# (1,366), SICI-style with brackets (234), a "doi:" prefix (2) and
# trailing whitespace (1).  URL prefixes and percent-encoding did not
# occur, but come from publisher pages and Crossref links.

@_XFAIL_SPLIT
@pytest.mark.parametrize('raw, expected', [
    ('10.3390/jof11090688', '10.3390/jof11090688'),
    ('10.3767/003158512X660562', '10.3767/003158512x660562'),
    ('10.1016/S0166-0616(14)60231-1', '10.1016/s0166-0616(14)60231-1'),
    ('doi:10.5248/116.513', '10.5248/116.513'),
    ('DOI: 10.5248/116.513', '10.5248/116.513'),
    ('10.5248/119 ', '10.5248/119'),
    ('  10.5248/119\n', '10.5248/119'),
    ('https://doi.org/10.3390/jof11090688', '10.3390/jof11090688'),
    ('http://dx.doi.org/10.3390/jof11090688', '10.3390/jof11090688'),
    ('https://dx.doi.org/10.3390/jof11090688', '10.3390/jof11090688'),
    ('HTTPS://DOI.ORG/10.3390/JOF11090688', '10.3390/jof11090688'),
    ('https://doi.org/10.1016/S0166-0616%2814%2960231-1',
     '10.1016/s0166-0616(14)60231-1'),
    # SICI: <, >, ; and : are part of the DOI and are kept.
    ('10.1002/(SICI)1097-4636(199601)30:1<1::AID-JBM1>3.0.CO;2-Q',
     '10.1002/(sici)1097-4636(199601)30:1<1::aid-jbm1>3.0.co;2-q'),
])
def test_normalize_doi(raw: str, expected: str) -> None:
    assert normalize_doi(raw) == expected


@_XFAIL_SPLIT
@pytest.mark.parametrize('raw', [
    None, '', '   ', 'doi:', 'https://doi.org/',
    'https://example.org/paper.pdf', 'PMC12345', '11.1234/not-a-doi',
])
def test_normalize_doi_without_a_doi(raw: Optional[str]) -> None:
    assert normalize_doi(raw) is None


@_XFAIL_SPLIT
@pytest.mark.parametrize('raw', [
    '10.3767/003158512X660562', 'doi:10.5248/116.513',
    'https://doi.org/10.1016/S0166-0616%2814%2960231-1',
])
def test_normalize_doi_is_idempotent(raw: str) -> None:
    once = normalize_doi(raw)
    assert normalize_doi(once) == once


# --- buckets and splits -------------------------------------------------

@_XFAIL_SPLIT
def test_bucket_is_the_salted_hash() -> None:
    doi = '10.3390/jof11090688'
    digest = hashlib.sha256(f'{SALT}\0{doi}'.encode('utf-8')).hexdigest()
    assert bucket(doi) == int(digest, 16) % BUCKETS


@_XFAIL_SPLIT
@pytest.mark.parametrize('number, expected', [
    (0, Split.TEST), (14, Split.TEST), (15, Split.DEV), (24, Split.DEV),
    (25, Split.TRAIN), (99, Split.TRAIN),
])
def test_split_of_bucket(number: int, expected: Split) -> None:
    assert split_of_bucket(number) is expected


@_XFAIL_SPLIT
@pytest.mark.parametrize('number', [-1, 100])
def test_split_of_bucket_refuses_out_of_range(number: int) -> None:
    with pytest.raises(ValueError):
        split_of_bucket(number)


# Pinned from the spec on 2026-12-14.  If any of these moves, the split
# changed: that needs a new SPLIT_VERSION, not a new pin.
PINNED = [
    ('10.1016/S0166-0616(14)60231-1', Split.TEST),     # bucket 0
    ('10.5248/119 ', Split.TEST),                       # bucket 3
    ('10.3390/jof11090688', Split.DEV),                 # bucket 15
    ('10.4489/MYCO.2011.39.1.001', Split.DEV),          # bucket 17
    ('10.3390/jof10120812', Split.DEV),                 # bucket 20
    ('10.3897/mycokeys.1.1', Split.TRAIN),              # bucket 40
    ('10.1016/j.mmcr.2024.100681', Split.TRAIN),        # bucket 42
    ('10.3767/003158512X660562', Split.TRAIN),          # bucket 48
]


@_XFAIL_SPLIT
@pytest.mark.parametrize('doi, expected', PINNED)
def test_pinned_splits(doi: str, expected: Split) -> None:
    assert split_for(doi) is expected


@_XFAIL_SPLIT
def test_every_form_of_a_doi_has_one_split() -> None:
    # The point of splitting on the DOI: two ingest documents of the
    # same article, written differently, land together.
    forms = ['10.1016/S0166-0616(14)60231-1',
             '10.1016/s0166-0616(14)60231-1',
             'doi:10.1016/S0166-0616(14)60231-1',
             'https://doi.org/10.1016/S0166-0616%2814%2960231-1',
             ' 10.1016/S0166-0616(14)60231-1 ']
    assert {split_for(form) for form in forms} == {Split.TEST}


@_XFAIL_SPLIT
@pytest.mark.parametrize('doi', [None, '', 'PMC12345'])
def test_no_doi_is_training_never_test(doi: Optional[str]) -> None:
    assert split_for(doi) is Split.TRAIN


def _synthetic_dois(count: int) -> list[str]:
    return [f'10.9999/skol.{n}' for n in range(count)]


@_XFAIL_SPLIT
def test_fractions_are_near_15_10_75() -> None:
    dois = _synthetic_dois(20000)
    splits = [split_for(doi) for doi in dois]
    share = {s: splits.count(s) / len(dois) for s in Split}
    assert share[Split.TEST] == pytest.approx(0.15, abs=0.01)
    assert share[Split.DEV] == pytest.approx(0.10, abs=0.01)
    assert share[Split.TRAIN] == pytest.approx(0.75, abs=0.01)


@_XFAIL_SPLIT
def test_split_does_not_follow_the_processing_shards() -> None:
    # Each structure_ocr shard holds about 15% test documents.
    dois = _synthetic_dois(20000)
    for shard in (1, 2, 3, 4):
        in_shard = [d for d in dois if shard_of(d, 4) == shard]
        test = sum(split_for(d) is Split.TEST for d in in_shard)
        assert test / len(in_shard) == pytest.approx(0.15, abs=0.02)
