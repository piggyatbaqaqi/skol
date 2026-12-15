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
import hashlib
import re
import urllib.parse
from typing import Optional

SPLIT_VERSION = 'split-1'
# Salted so the split can't line up with structure_ocr.shard_of, which
# hashes the ingest id unsalted.
SALT = 'skol-e6-eval-split-1'
TEST_BELOW = 15   # buckets 0-14: test (15%)
DEV_BELOW = 25    # buckets 15-24: development (10%); the rest training
BUCKETS = 100

# A leading resolver URL (either scheme, with or without dx.) or "doi:".
_PREFIX = re.compile(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)',
                     re.IGNORECASE)
# What is left must look like a DOI: the 10. directory, a registrant
# code, a slash, and a suffix without whitespace.
_DOI = re.compile(r'^10\.\d{4,9}/\S+$')


class Split(str, enum.Enum):
    """Which set a document belongs to."""

    TEST = 'test'
    DEV = 'dev'
    TRAIN = 'train'


def normalize_doi(raw: Optional[str]) -> Optional[str]:
    """The DOI in ``raw`` in one canonical form; None when there is
    none.

    Strips whitespace and a leading resolver URL or ``doi:``,
    percent-decodes and lowercases (DOIs are case-insensitive).  SICI
    characters such as ``<``, ``>`` and ``;`` are part of the DOI and
    are kept.
    """
    if raw is None:
        return None
    text = _PREFIX.sub('', raw.strip(), count=1)
    text = urllib.parse.unquote(text).strip().lower()
    return text if _DOI.match(text) else None


def bucket(doi: str) -> int:
    """The bucket, 0 to ``BUCKETS - 1``, of a normalized DOI."""
    digest = hashlib.sha256(f'{SALT}\0{doi}'.encode('utf-8')).hexdigest()
    return int(digest, 16) % BUCKETS


def split_of_bucket(number: int) -> Split:
    """The split a bucket belongs to.

    Raises:
        ValueError: For a number outside 0 to ``BUCKETS - 1``.
    """
    if not 0 <= number < BUCKETS:
        raise ValueError(f'bucket must be 0 to {BUCKETS - 1}, got {number}')
    if number < TEST_BELOW:
        return Split.TEST
    if number < DEV_BELOW:
        return Split.DEV
    return Split.TRAIN


def split_for(doi: Optional[str]) -> Split:
    """The split of a document with this DOI, in any of its written
    forms; training when there is no DOI or it isn't one."""
    key = normalize_doi(doi)
    return Split.TRAIN if key is None else split_of_bucket(bucket(key))
