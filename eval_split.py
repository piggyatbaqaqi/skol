"""Test, development and training split for E6-eval (Trello Em2xTM4Q).

A document's split is a fixed function of its normalized DOI, so every
ingest document of the same article lands in the same split, and the
split is decided before any result is read.  Design:
docs/plans/e6-eval-split.md.

``SPLIT_VERSION`` names the salt, the normalization and the thresholds
together.  Changing any of them is a new version; a document is never
quietly reassigned.
"""
from __future__ import annotations

import enum
from typing import Optional

SPLIT_VERSION = 'split-1'
# Salted so the split can't line up with structure_ocr.shard_of, which
# hashes the ingest id unsalted.
SALT = 'skol-e6-eval-split-1'
TEST_BELOW = 15   # buckets 0-14: test (15%)
DEV_BELOW = 25    # buckets 15-24: development (10%); the rest training
BUCKETS = 100


class Split(str, enum.Enum):
    """Which set a document belongs to."""

    TEST = 'test'
    DEV = 'dev'
    TRAIN = 'train'


def normalize_doi(raw: Optional[str]) -> Optional[str]:
    """The DOI in ``raw`` in one canonical form; None when there is
    none.  (Not yet implemented.)"""
    raise NotImplementedError('normalize_doi: E6-eval-1')


def bucket(doi: str) -> int:
    """The bucket, 0 to ``BUCKETS - 1``, of a normalized DOI.  (Not yet
    implemented.)"""
    raise NotImplementedError('bucket: E6-eval-1')


def split_of_bucket(number: int) -> Split:
    """The split a bucket belongs to.  (Not yet implemented.)"""
    raise NotImplementedError('split_of_bucket: E6-eval-1')


def split_for(doi: Optional[str]) -> Split:
    """The split of a document with this DOI, in any of its written
    forms; training when there is no DOI.  (Not yet implemented.)"""
    raise NotImplementedError('split_for: E6-eval-1')
