"""
Content licence policy: classify a rights statement and decide whether
SKOL may ingest it.

The policy lives in ``data/approved_licenses.json`` (found through
``skol_share``); the rule behind it is in ``docs/approved-licenses.md``.
A licence is identified by a stable id (SPDX where one exists), never
by the raw statement.
"""

import copy
import datetime
import fnmatch
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from skol_share import share_file

POLICY_FILE = 'approved_licenses.json'

# Verdicts whose rights statement establishes nothing (blank, "Not
# specified", "Other"); None, an unrecognised statement, is one too.
# Only these may be overridden by the date rule or by an operator's
# licence assertion.  "No known copyright restrictions" is not one: it
# states the scanning institution's due diligence (operator, 2026-12-12).
UNESTABLISHED = frozenset({'unspecified'})

# creativecommons.org/licenses/<family>/<version>[/<jurisdiction>]
_CC_URL = re.compile(
    r'^creativecommons\.org/licenses/([a-z-]+)/(\d+(?:\.\d+)?)'
    r'(?:/([a-z]+))?$')
# SPDX-style CC id: CC-BY-NC-SA-4.0, or a port such as CC-BY-NC-ND-3.0-FR
_CC_SPDX = re.compile(
    r'^cc-((?:by)(?:-(?:nc|sa|nd))*)-(\d+(?:\.\d+)?)(?:-([a-z]+))?$')
# Fields every rightsholder permission must carry.
_PERMISSION_FIELDS = (
    'id', 'source', 'licenses', 'granted_by', 'date', 'evidence')
# Trailing parts of a CC URL that do not change the licence.
_URL_SUFFIX = re.compile(r'/(legalcode|deed)(\.[a-z_-]+)?$')


class LicensePolicy:
    """Classify rights statements against an approved-licence list."""

    _approved: Dict[str, bool]
    _strings: Dict[str, str]
    _urls: Dict[str, str]
    _cc_families: Dict[str, bool]
    _by_date: Optional[Dict[str, Any]]
    _permissions: List[Dict[str, Any]]

    def __init__(self, policy: Dict[str, Any]) -> None:
        """Build the matcher tables from a parsed policy document."""
        self._approved = {}
        self._strings = {}
        self._urls = {}
        for entry in policy.get('licenses', []):
            license_id = entry['id']
            self._approved[license_id] = bool(entry['approved'])
            for raw in entry.get('strings', []):
                self._strings[self._normalize_string(raw)] = license_id
            for url in entry.get('urls', []):
                norm = self._normalize_url(url) or url.strip().lower()
                self._urls[norm] = license_id
        self._cc_families = {
            family.lower(): bool(ok)
            for family, ok in policy.get('creative_commons', {}).items()}
        self._by_date = policy.get('public_domain_by_date')
        self._permissions = self._check_permissions(
            policy.get('permissions', []))

    @staticmethod
    def _check_permissions(
            grants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Refuse a grant missing a field, with no licences, or whose
        id repeats another's."""
        seen = set()
        for grant in grants:
            missing = [f for f in _PERMISSION_FIELDS if not grant.get(f)]
            if missing:
                raise ValueError(
                    f"permission {grant.get('id')!r} needs "
                    f"{', '.join(missing)}")
            if grant['id'] in seen:
                raise ValueError(f"duplicate permission id {grant['id']!r}")
            seen.add(grant['id'])
        return copy.deepcopy(grants)

    @classmethod
    def from_file(cls, path: Path) -> 'LicensePolicy':
        """Load the policy from a JSON file."""
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))

    @classmethod
    def default(cls) -> 'LicensePolicy':
        """Load the shipped policy (``skol_share``'s approved_licenses.json)."""
        return cls.from_file(share_file(POLICY_FILE))

    @staticmethod
    def _normalize_url(raw: str) -> Optional[str]:
        """``host/path`` without scheme, ``www.``, deed/legalcode suffix
        or trailing slash, lower-cased; None if ``raw`` is not a URL."""
        text = raw.strip().lower()
        match = re.match(r'^https?://(.*)$', text)
        if not match:
            return None
        rest = match.group(1)
        if rest.startswith('www.'):
            rest = rest[4:]
        rest = rest.rstrip('/')
        rest = _URL_SUFFIX.sub('', rest).rstrip('/')
        return rest

    @staticmethod
    def _normalize_string(raw: str) -> str:
        """Lower-cased, whitespace-collapsed statement without a final
        period (BHL writes the same statement with and without one)."""
        text = ' '.join(raw.split()).lower()
        return text[:-1].rstrip() if text.endswith('.') else text

    def _cc_id(self, family: str, version: str,
               port: Optional[str] = None) -> Optional[str]:
        """``CC-<FAMILY>-<version>[-<PORT>]`` for a family the policy
        lists."""
        if family not in self._cc_families:
            return None
        suffix = f'-{port.upper()}' if port else ''
        return f'CC-{family.upper()}-{version}{suffix}'

    def classify(self, raw: Optional[str]) -> Optional[str]:
        """
        Return the licence id for a rights statement.

        Blank or None is ``'unspecified'``.  Creative Commons URLs and
        SPDX-style CC ids map to ``CC-<FAMILY>-<version>``, or
        ``CC-<FAMILY>-<version>-<PORT>`` for a jurisdiction port such as
        ``by-nc-nd/3.0/fr``, which keeps its family's verdict.  Returns None
        for a statement the policy does not recognise.
        """
        if raw is None or not raw.strip():
            return 'unspecified'
        text = self._normalize_string(raw)
        if text in self._strings:
            return self._strings[text]
        url = self._normalize_url(raw)
        if url is not None:
            if url in self._urls:
                return self._urls[url]
            cc = _CC_URL.match(url)
            if cc:
                return self._cc_id(cc.group(1), cc.group(2), cc.group(3))
            return None
        spdx = _CC_SPDX.match(text)
        if spdx:
            return self._cc_id(spdx.group(1), spdx.group(2), spdx.group(3))
        return None

    @staticmethod
    def is_unestablished(license_id: Optional[str]) -> bool:
        """True for a verdict that establishes nothing (see
        UNESTABLISHED), including None (unrecognised)."""
        return license_id is None or license_id in UNESTABLISHED

    def permission(
        self, source: str, license_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """
        The rightsholder's grant that lets ``source`` ingest
        ``license_id`` though the licence itself is not approved
        (``permissions`` in the policy; Trello 703uNmmA).  A grant's
        ``licenses`` entries are fnmatch patterns over licence ids,
        matched case-sensitively (``CC-BY-NC-ND-*``).

        Returns:
            A copy of the grant, or None if no grant covers the pair.
        """
        if license_id is None:
            return None
        for grant in self._permissions:
            if grant['source'] == source and any(
                    fnmatch.fnmatchcase(license_id, pattern)
                    for pattern in grant['licenses']):
                return copy.deepcopy(grant)
        return None

    def is_approved(self, license_id: Optional[str]) -> bool:
        """True only for a recognised, approved licence id."""
        if license_id is None:
            return False
        if license_id in self._approved:
            return self._approved[license_id]
        spdx = _CC_SPDX.match(license_id.lower())
        if spdx:
            return self._cc_families.get(spdx.group(1), False)
        return False

    def evaluate(
        self,
        raws: Iterable[Optional[str]],
        year: Optional[int] = None,
        current_year: Optional[int] = None,
    ) -> Tuple[Optional[str], Optional[str], bool]:
        """
        Decide from statements in priority order (e.g. LicenseUrl, then
        CopyrightStatus): the first non-blank one decides.

        If that verdict is one the policy's ``public_domain_by_date``
        overrides (unspecified, unrecognised) and
        ``year`` is before ``current_year`` (default: this year) minus
        its ``years``, the work is public domain by date instead.

        Returns:
            (license_id, raw statement used, approved).  All blank gives
            ``('unspecified', None, False)``; an unrecognised statement
            gives ``(None, raw, False)``; the date rule gives
            ``('public-domain-by-date', raw, True)``.
        """
        verdict: Tuple[Optional[str], Optional[str], bool] = (
            'unspecified', None, False)
        for raw in raws:
            if raw is None or not raw.strip():
                continue
            license_id = self.classify(raw)
            verdict = (license_id, raw, self.is_approved(license_id))
            break
        return self._apply_date_rule(verdict, year, current_year)

    def _apply_date_rule(
        self,
        verdict: Tuple[Optional[str], Optional[str], bool],
        year: Optional[int],
        current_year: Optional[int],
    ) -> Tuple[Optional[str], Optional[str], bool]:
        """Public domain by date for an old work whose stated rights
        establish nothing (see evaluate)."""
        rule = self._by_date
        license_id, raw, approved = verdict
        if rule is None or year is None or approved:
            return verdict
        kind = 'unrecognised' if license_id is None else license_id
        if kind not in rule.get('overrides', []):
            return verdict
        now = (current_year if current_year is not None
               else datetime.date.today().year)
        if year < now - int(rule['years']):
            return rule['id'], raw, True
        return verdict
