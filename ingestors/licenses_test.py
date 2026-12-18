"""Tests for ingestors/licenses.py and the shipped approved-licence list."""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

# skol_share is a top-level module of the checkout (as in
# particle_detector_test.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from .licenses import LicensePolicy  # noqa: E402

SHIPPED = Path(__file__).resolve().parent.parent / 'data' / \
    'approved_licenses.json'

MINI: Dict[str, Any] = {
    'version': 1,
    'licenses': [
        {'id': 'public-domain', 'approved': True,
         'strings': ['NOT_IN_COPYRIGHT'],
         'urls': ['creativecommons.org/publicdomain/mark/1.0']},
        {'id': 'unspecified', 'approved': False,
         'strings': ['', 'Other'], 'urls': []},
    ],
    'creative_commons': {'by': True, 'by-nd': False},
}


class TestShippedFile:
    def test_is_valid_json_with_the_expected_shape(self) -> None:
        policy = json.loads(SHIPPED.read_text())
        assert policy['version'] == 1
        ids = [entry['id'] for entry in policy['licenses']]
        assert len(ids) == len(set(ids))
        assert set(policy['creative_commons']) == {
            'by', 'by-sa', 'by-nc', 'by-nc-sa', 'by-nd', 'by-nc-nd'}


class TestShippedPolicy:
    """Pins the operator's rule of 2026-11-23 (docs/approved-licenses.md)."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy.from_file(SHIPPED)

    @pytest.mark.parametrize('raw,expected', [
        ('NOT_IN_COPYRIGHT', 'public-domain'),
        # BHL's wording on Lloyd v.1 and v.6 (items 245896, 246297).
        ('Public domain. The BHL considers that this work is no longer '
         'under copyright protection.', 'public-domain'),
        ('https://creativecommons.org/publicdomain/zero/1.0/', 'CC0-1.0'),
        ('http://creativecommons.org/licenses/by/4.0/', 'CC-BY-4.0'),
        ('https://creativecommons.org/licenses/by-sa/3.0/', 'CC-BY-SA-3.0'),
        ('https://creativecommons.org/licenses/by-nc/2.5/', 'CC-BY-NC-2.5'),
        ('https://creativecommons.org/licenses/by-nc-sa/4.0/',
         'CC-BY-NC-SA-4.0'),
    ])
    def test_approved(self, policy: LicensePolicy, raw: str,
                      expected: str) -> None:
        assert policy.classify(raw) == expected
        assert policy.is_approved(expected)

    @pytest.mark.parametrize('raw,expected', [
        ('https://creativecommons.org/licenses/by-nd/4.0/', 'CC-BY-ND-4.0'),
        ('https://creativecommons.org/licenses/by-nc-nd/3.0/',
         'CC-BY-NC-ND-3.0'),
        ('Not specified', 'unspecified'),
        ('Other', 'unspecified'),
        ('', 'unspecified'),
        (None, 'unspecified'),
    ])
    def test_rejected(self, policy: LicensePolicy, raw: str,
                      expected: str) -> None:
        assert policy.classify(raw) == expected
        assert not policy.is_approved(expected)

    def test_public_domain_by_date_cutoff_is_95_years(
            self, policy: LicensePolicy) -> None:
        # Operator, 2026-11-23: works published before current year - 95
        # are public domain (US term for published works; author death
        # dates are not looked up).
        raw = ('Not provided. Contact Holding Institution to verify '
               'copyright status.')
        assert policy.evaluate([raw], year=1930, current_year=2026) == (
            'public-domain-by-date', raw, True)
        assert policy.evaluate([raw], year=1931, current_year=2026) == (
            None, raw, False)

    @pytest.mark.parametrize('raw', [
        'https://cdla.dev/permissive-2-0/',
        'CDLA-Permissive-2.0',
        'Community Data License Agreement - Permissive - Version 2.0',
    ])
    def test_cdla_permissive_2_0_is_approved(self, policy: LicensePolicy,
                                             raw: str) -> None:
        # Operator, 2026-11-27: a permissive data licence with no use or
        # field restriction; approved for content as well as components.
        assert policy.classify(raw) == 'CDLA-Permissive-2.0'
        assert policy.is_approved('CDLA-Permissive-2.0')

    @pytest.mark.parametrize('raw', [
        # Crossref deposits both spellings for Fungal Genetics and
        # Biology (1087-1845); Elsevier's API gives the same URL in
        # coredata/openaccessUserLicense.
        'http://www.elsevier.com/open-access/userlicense/1.0/',
        'https://www.elsevier.com/open-access/userlicense/1.0/',
        'https://www.elsevier.com/about/policies-and-standards/'
        'open-access-licenses/elsevier-user',
    ])
    def test_elsevier_user_license_is_recognised_and_rejected(
            self, policy: LicensePolicy, raw: str) -> None:
        # Operator, 2026-12-12: "may not redistribute, display or adapt"
        # -- stricter than ND, so rejected.
        assert policy.classify(raw) == 'elsevier-oa-user-license'
        assert not policy.is_approved('elsevier-oa-user-license')

    def test_date_rule_does_not_override_elsevier_user_license(
            self, policy: LicensePolicy) -> None:
        # A recognised licence keeps its verdict; only unestablished
        # statements fall to public-domain-by-date.
        raw = 'http://www.elsevier.com/open-access/userlicense/1.0/'
        assert policy.evaluate([raw], year=1900, current_year=2026) == (
            'elsevier-oa-user-license', raw, False)

    def test_bhl_in_copyright_statement_is_unrecognised(
            self, policy: LicensePolicy) -> None:
        # BHL pairs this status with a LicenseUrl; the URL decides.
        raw = ('In copyright. Digitized with the permission of the '
               'rights holder.')
        assert policy.classify(raw) is None


class TestClassify:
    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy(MINI)

    @pytest.mark.parametrize('raw', [
        'https://creativecommons.org/licenses/by/4.0/',
        'http://creativecommons.org/licenses/by/4.0',
        'https://www.creativecommons.org/licenses/by/4.0/',
        'https://creativecommons.org/licenses/by/4.0/legalcode',
        'https://creativecommons.org/licenses/by/4.0/deed.en',
        'HTTPS://CreativeCommons.org/licenses/BY/4.0/',
        '  https://creativecommons.org/licenses/by/4.0/  ',
        'CC-BY-4.0',
        'cc-by-4.0',
    ])
    def test_cc_by_spellings(self, policy: LicensePolicy, raw: str) -> None:
        assert policy.classify(raw) == 'CC-BY-4.0'

    def test_cc_family_missing_from_policy_is_unrecognised(
            self, policy: LicensePolicy) -> None:
        assert policy.classify(
            'https://creativecommons.org/licenses/by-sa/4.0/') is None

    def test_strings_match_case_and_space_insensitively(
            self, policy: LicensePolicy) -> None:
        assert policy.classify('  not_in_copyright ') == 'public-domain'

    def test_url_matcher(self, policy: LicensePolicy) -> None:
        assert policy.classify(
            'https://creativecommons.org/publicdomain/mark/1.0/') \
            == 'public-domain'

    def test_unknown_url_and_text(self, policy: LicensePolicy) -> None:
        assert policy.classify('https://example.org/licence') is None
        assert policy.classify('All rights reserved') is None

    def test_is_approved(self, policy: LicensePolicy) -> None:
        assert policy.is_approved('public-domain')
        assert policy.is_approved('CC-BY-4.0')
        assert not policy.is_approved('CC-BY-ND-4.0')
        assert not policy.is_approved('unspecified')
        assert not policy.is_approved(None)
        assert not policy.is_approved('CC-BY-SA-4.0')  # family not listed
        assert not policy.is_approved('made-up')


class TestNormalizeUrl:
    def test_strips_scheme_www_suffix_and_slash(self) -> None:
        norm = LicensePolicy._normalize_url
        assert norm('https://www.creativecommons.org/licenses/by/4.0/'
                    'legalcode.de') == 'creativecommons.org/licenses/by/4.0'
        assert norm('http://Example.org/Path/') == 'example.org/path'
        assert norm('NOT_IN_COPYRIGHT') is None


class TestEvaluate:
    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy(MINI)

    def test_first_non_blank_decides(self, policy: LicensePolicy) -> None:
        assert policy.evaluate(
            [None, '', 'https://creativecommons.org/licenses/by-nd/4.0/',
             'NOT_IN_COPYRIGHT']) == (
            'CC-BY-ND-4.0',
            'https://creativecommons.org/licenses/by-nd/4.0/', False)

    def test_approved(self, policy: LicensePolicy) -> None:
        assert policy.evaluate([None, 'NOT_IN_COPYRIGHT']) == (
            'public-domain', 'NOT_IN_COPYRIGHT', True)

    def test_all_blank_is_unspecified(self, policy: LicensePolicy) -> None:
        assert policy.evaluate([None, '  ']) == ('unspecified', None, False)

    def test_unrecognised(self, policy: LicensePolicy) -> None:
        assert policy.evaluate(['Rights reserved']) == (
            None, 'Rights reserved', False)


BY_DATE_POLICY: Dict[str, Any] = dict(MINI, public_domain_by_date={
    'id': 'public-domain-by-date', 'years': 95,
    'overrides': ['unspecified', 'no-known-copyright', 'unrecognised']})
BY_DATE_POLICY['licenses'] = MINI['licenses'] + [
    {'id': 'no-known-copyright', 'approved': False,
     'strings': ['No known copyright restrictions'], 'urls': []}]


class TestPublicDomainByDate:
    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy(BY_DATE_POLICY)

    @pytest.mark.parametrize('raws', [
        [None, 'Other'],                          # unspecified
        [None, None],                             # all blank
        ['No known copyright restrictions'],      # no-known-copyright
        ['Not in copyright. The BHL knows of no copyright restrictions '
         'on this item.'],                        # unrecognised
    ])
    def test_old_work_with_unestablished_rights_is_public_domain(
            self, policy: LicensePolicy, raws: Any) -> None:
        license_id, _raw, approved = policy.evaluate(
            raws, year=1905, current_year=2026)
        assert (license_id, approved) == ('public-domain-by-date', True)

    def test_raw_statement_is_kept(self, policy: LicensePolicy) -> None:
        assert policy.evaluate(['Other'], year=1905, current_year=2026) \
            == ('public-domain-by-date', 'Other', True)

    def test_cutoff_is_strictly_before(self, policy: LicensePolicy) -> None:
        # 2026 - 95 = 1931: 1931 is not before it.
        assert policy.evaluate(['Other'], year=1931, current_year=2026) \
            == ('unspecified', 'Other', False)

    def test_year_just_before_the_cutoff(self,
                                         policy: LicensePolicy) -> None:
        assert policy.evaluate(['Other'], year=1930,
                               current_year=2026)[2] is True

    def test_positive_licences_keep_their_verdict(
            self, policy: LicensePolicy) -> None:
        nd = 'https://creativecommons.org/licenses/by-nd/4.0/'
        assert policy.evaluate([nd], year=1900, current_year=2026) == (
            'CC-BY-ND-4.0', nd, False)
        assert policy.evaluate(['NOT_IN_COPYRIGHT'], year=1900,
                               current_year=2026) == (
            'public-domain', 'NOT_IN_COPYRIGHT', True)

    def test_no_year_no_rule(self, policy: LicensePolicy) -> None:
        assert policy.evaluate(['Other'], year=None, current_year=2026) \
            == ('unspecified', 'Other', False)

    def test_policy_without_the_block_has_no_rule(self) -> None:
        assert LicensePolicy(MINI).evaluate(
            ['Other'], year=1800, current_year=2026)[2] is False

    def test_current_year_defaults_to_today(
            self, policy: LicensePolicy) -> None:
        import datetime
        this_year = datetime.date.today().year
        assert policy.evaluate(['Other'], year=this_year - 96)[2] is True
        assert policy.evaluate(['Other'], year=this_year - 95)[2] is False


NKC_FULL = ('No known copyright restrictions as determined by scanning '
            'institution.')


class TestNoKnownCopyright:
    """BHL's "No known copyright restrictions as determined by scanning
    institution" is a positive statement of the scanning institution's
    due diligence; approved (operator, 2026-12-12)."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy.from_file(SHIPPED)

    @pytest.mark.parametrize('raw', [NKC_FULL,
                                     'No known copyright restrictions'])
    def test_approved(self, policy: LicensePolicy, raw: str) -> None:
        assert policy.classify(raw) == 'no-known-copyright'
        assert policy.is_approved('no-known-copyright')

    @pytest.mark.parametrize('year', [1900, 1931, 2000])
    def test_keeps_its_own_id_at_any_date(self, policy: LicensePolicy,
                                          year: int) -> None:
        assert policy.evaluate([NKC_FULL], year=year, current_year=2026) \
            == ('no-known-copyright', NKC_FULL, True)

    def test_date_rule_no_longer_lists_it(self) -> None:
        overrides = json.loads(SHIPPED.read_text())[
            'public_domain_by_date']['overrides']
        assert 'no-known-copyright' not in overrides


NIC_FULL = ('Not in copyright. The BHL knows of no copyright restrictions '
            'on this item.')


class TestNotInCopyright:
    """BHL's "Not in copyright. The BHL knows of no copyright
    restrictions on this item." is public domain (operator,
    2026-12-12)."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy.from_file(SHIPPED)

    @pytest.mark.parametrize('raw', [
        NIC_FULL,
        NIC_FULL.upper(),
        'Not in copyright.  The BHL knows of no copyright\nrestrictions '
        'on this item.',
    ])
    def test_is_public_domain(self, policy: LicensePolicy,
                              raw: str) -> None:
        assert policy.classify(raw) == 'public-domain'
        assert policy.is_approved(policy.classify(raw))

    @pytest.mark.parametrize('year', [None, 1900, 1931, 2008])
    def test_public_domain_at_any_date(self, policy: LicensePolicy,
                                       year: Any) -> None:
        assert policy.evaluate([NIC_FULL], year=year, current_year=2026) \
            == ('public-domain', NIC_FULL, True)

    @pytest.mark.parametrize('raw', [
        'In copyright. Digitized with the permission of the rights holder.',
        'In copyright.',
        'Not in copyright. The BHL knows of no copyright restrictions '
        'on this item, except the cover.',
    ])
    def test_other_wordings_are_not_public_domain(
            self, policy: LicensePolicy, raw: str) -> None:
        assert policy.classify(raw) != 'public-domain'
        assert not policy.is_approved(policy.classify(raw))


class TestTrailingPeriod:
    """BHL writes the same statement with and without a final period
    (Buller, Researches on Fungi v.3 and v.6, items 26509 and 23618,
    2026-12-12: no period)."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy.from_file(SHIPPED)

    @pytest.mark.parametrize('raw,expected', [
        ('No known copyright restrictions as determined by scanning '
         'institution', 'no-known-copyright'),
        ('Not in copyright. The BHL knows of no copyright restrictions '
         'on this item', 'public-domain'),
        ('Public domain. The BHL considers that this work is no longer '
         'under copyright protection', 'public-domain'),
        ('No known copyright restrictions.', 'no-known-copyright'),
    ])
    def test_final_period_does_not_matter(
            self, policy: LicensePolicy, raw: str, expected: str) -> None:
        assert policy.classify(raw) == expected
        assert policy.is_approved(expected)

    @pytest.mark.parametrize('raw', ['Other.', 'Not specified.'])
    def test_unestablished_with_a_period(self, policy: LicensePolicy,
                                         raw: str) -> None:
        assert policy.classify(raw) == 'unspecified'


class TestIsUnestablished:
    @pytest.mark.parametrize('license_id,expected', [
        ('unspecified', True),
        ('no-known-copyright', False),
        (None, True),
        ('public-domain', False),
        ('public-domain-by-date', False),
        ('CC-BY-ND-4.0', False),
        ('CC-BY-4.0', False),
    ])
    def test_verdicts(self, license_id: Any, expected: bool) -> None:
        assert LicensePolicy.is_unestablished(license_id) is expected


class TestLoading:
    def test_from_file(self, tmp_path: Path) -> None:
        path = tmp_path / 'p.json'
        path.write_text(json.dumps(MINI))
        assert LicensePolicy.from_file(path).classify(
            'NOT_IN_COPYRIGHT') == 'public-domain'

    def test_default_reads_the_share_file(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / 'approved_licenses.json').write_text(json.dumps(MINI))
        monkeypatch.setenv('SKOL_SHARE', str(tmp_path))
        policy = LicensePolicy.default()
        assert policy.classify('Other') == 'unspecified'
        assert policy.classify(
            'https://creativecommons.org/licenses/by-sa/4.0/') is None


COMPONENTS = SHIPPED.parent / 'approved_component_licenses.json'


class TestShippedComponentList:
    """Pins the component rule (software and models; docs/approved-licenses.md).

    Nothing reads this file at run time yet; it is the machine-readable
    record of the rule and of the operator's decisions under it.
    """

    @pytest.fixture
    def components(self) -> Dict[str, Any]:
        components: Dict[str, Any] = json.loads(COMPONENTS.read_text())
        return components

    def test_shape(self, components: Dict[str, Any]) -> None:
        assert components['version'] == 1
        assert components['osi_approved'] is True
        assert components['reject_non_commercial'] is True
        for key in ('exceptions', 'rejected'):
            ids = [entry['id'] for entry in components[key]]
            assert len(ids) == len(set(ids))
            for entry in components[key]:
                assert {'id', 'basis', 'decided_by', 'date'} <= set(entry)
        approved = {e['id'] for e in components['exceptions']}
        rejected = {e['id'] for e in components['rejected']}
        assert not approved & rejected

    def test_cdla_permissive_2_0_is_an_exception(
            self, components: Dict[str, Any]) -> None:
        # Operator, 2026-11-27: Docling's TableFormer weights
        # (docling-project/docling-models).  OSI does not review data
        # licences.
        entry = {e['id']: e for e in components['exceptions']}[
            'CDLA-Permissive-2.0']
        assert entry['decided_by'] == 'operator'
        assert entry['date'] == '2026-11-27'

    def test_marker_weights_licence_is_rejected(
            self, components: Dict[str, Any]) -> None:
        # Operator, 2026-11-27: Marker, Surya and Indra weights carry a
        # modified AI Pubs OpenRAIL-M (use restrictions; free only under
        # $5M funding or revenue).
        entry = {e['id']: e for e in components['rejected']}[
            'LicenseRef-AI-Pubs-OpenRAIL-M-modified']
        assert entry['decided_by'] == 'operator'
        assert entry['date'] == '2026-11-27'


class TestPortedCreativeCommons:
    """Jurisdiction ports such as by-nc-nd/3.0/fr (Trello 703uNmmA).

    A port keeps its family's verdict; its id adds the jurisdiction in
    SPDX style (CC-BY-NC-ND-3.0-FR)."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy.from_file(SHIPPED)

    @pytest.mark.xfail(strict=True, reason='ported CC licences not yet')
    @pytest.mark.parametrize('raw', [
        # Ascomycete.org's DataCite rightsUri.
        'https://creativecommons.org/licenses/by-nc-nd/3.0/fr/',
        'http://creativecommons.org/licenses/by-nc-nd/3.0/fr',
        'https://creativecommons.org/licenses/by-nc-nd/3.0/fr/legalcode',
        'https://creativecommons.org/licenses/by-nc-nd/3.0/fr/deed.fr',
        'CC-BY-NC-ND-3.0-FR',
        'cc-by-nc-nd-3.0-fr',
    ])
    def test_classify_port(self, policy: LicensePolicy, raw: str) -> None:
        assert policy.classify(raw) == 'CC-BY-NC-ND-3.0-FR'

    @pytest.mark.xfail(strict=True, reason='ported CC licences not yet')
    def test_approved_family_port_is_approved(
            self, policy: LicensePolicy) -> None:
        assert policy.classify(
            'https://creativecommons.org/licenses/by/3.0/de/') == 'CC-BY-3.0-DE'
        assert policy.is_approved('CC-BY-3.0-DE')

    def test_nd_port_is_not_approved(self, policy: LicensePolicy) -> None:
        assert not policy.is_approved('CC-BY-NC-ND-3.0-FR')

    def test_port_of_a_family_missing_from_policy_is_unrecognised(
            self) -> None:
        assert LicensePolicy(MINI).classify(
            'https://creativecommons.org/licenses/by-sa/3.0/fr/') is None


ASCO_GRANT: Dict[str, Any] = {
    'id': 'ascomycete-org-2026-12-15',
    'source': 'ascomycete-org',
    'licenses': ['CC-BY-NC-ND-*'],
    'granted_by': 'Nicolas Van Vooren, technical director, Ascomycete.org',
    'date': '2026-12-15',
    'scope': 'Use of its published articles, including extraction of '
             'treatments; non-commercial use and attribution still apply.',
    'evidence': 'docs/permissions/grant.pdf',
}


def _with_permissions(*grants: Dict[str, Any]) -> Dict[str, Any]:
    return {**MINI,
            'creative_commons': {**MINI['creative_commons'],
                                 'by-nc-nd': False},
            'permissions': [dict(g) for g in grants]}


class TestPermissions:
    """A rightsholder's grant for one source (Trello 703uNmmA).

    It approves the licences it lists for that source only.  An entry
    may be an fnmatch pattern over licence ids: Ascomycete.org's
    ``CC-BY-NC-ND-*`` covers every version and port of BY-NC-ND
    (operator, 2026-12-18).  The licence
    verdict itself stays honest: evaluate and is_approved ignore it,
    and the caller records the grant beside the licence."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy(_with_permissions(ASCO_GRANT))

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    @pytest.mark.parametrize('license_id', [
        'CC-BY-NC-ND-3.0-FR', 'CC-BY-NC-ND-3.0', 'CC-BY-NC-ND-4.0',
        'CC-BY-NC-ND-2.0-FR'])
    def test_grant_for_source_and_licence(
            self, policy: LicensePolicy, license_id: str) -> None:
        assert policy.permission('ascomycete-org', license_id) == ASCO_GRANT

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_returns_a_copy(self, policy: LicensePolicy) -> None:
        grant = policy.permission('ascomycete-org', 'CC-BY-NC-ND-3.0-FR')
        assert grant is not None
        grant['licenses'].append('*')
        assert policy.permission('ascomycete-org', 'CC-BY-ND-4.0') is None

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    @pytest.mark.parametrize('source,license_id', [
        ('other-journal', 'CC-BY-NC-ND-3.0-FR'),  # another source
        ('ascomycete-org', 'CC-BY-ND-4.0'),        # another family
        ('ascomycete-org', 'CC-BY-NC-4.0'),
        ('ascomycete-org', 'cc-by-nc-nd-4.0'),     # ids are exact case
        ('ascomycete-org', 'unspecified'),
        ('ascomycete-org', None),                  # unrecognised
    ])
    def test_no_grant(self, policy: LicensePolicy, source: str,
                      license_id: Any) -> None:
        assert policy.permission(source, license_id) is None

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_policy_without_permissions_grants_nothing(self) -> None:
        assert LicensePolicy(MINI).permission(
            'ascomycete-org', 'CC-BY-NC-ND-3.0-FR') is None

    def test_verdict_stays_honest(self, policy: LicensePolicy) -> None:
        assert not policy.is_approved('CC-BY-NC-ND-3.0-FR')
        assert policy.evaluate(['CC-BY-NC-ND-4.0'])[2] is False

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    @pytest.mark.parametrize('field', [
        'id', 'source', 'licenses', 'granted_by', 'date', 'evidence'])
    def test_missing_field_is_refused(self, field: str) -> None:
        grant = {k: v for k, v in ASCO_GRANT.items() if k != field}
        with pytest.raises(ValueError, match=field):
            LicensePolicy(_with_permissions(grant))

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_empty_licence_list_is_refused(self) -> None:
        with pytest.raises(ValueError, match='licenses'):
            LicensePolicy(_with_permissions({**ASCO_GRANT, 'licenses': []}))

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_duplicate_ids_are_refused(self) -> None:
        with pytest.raises(ValueError, match='ascomycete-org-2026-12-15'):
            LicensePolicy(_with_permissions(ASCO_GRANT, ASCO_GRANT))


class TestShippedPermissions:
    """Pins the Ascomycete.org grant of 2026-12-15
    (docs/approved-licenses.md, Rightsholder permissions)."""

    @pytest.fixture
    def policy(self) -> LicensePolicy:
        return LicensePolicy.from_file(SHIPPED)

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    @pytest.mark.parametrize('license_id', [
        'CC-BY-NC-ND-3.0-FR', 'CC-BY-NC-ND-4.0'])
    def test_any_by_nc_nd_is_granted(self, policy: LicensePolicy,
                                     license_id: str) -> None:
        assert policy.permission('ascomycete-org', license_id) is not None

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_no_other_licence_is_granted(
            self, policy: LicensePolicy) -> None:
        assert policy.permission('ascomycete-org', 'CC-BY-ND-4.0') is None

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_ascomycete_org_datacite_licence_is_granted(
            self, policy: LicensePolicy) -> None:
        raw = 'https://creativecommons.org/licenses/by-nc-nd/3.0/fr/'
        license_id, used, approved = policy.evaluate([raw])
        assert (license_id, used, approved) == (
            'CC-BY-NC-ND-3.0-FR', raw, False)
        grant = policy.permission('ascomycete-org', license_id)
        assert grant is not None
        assert grant['date'] == '2026-12-15'
        assert grant['granted_by'].startswith('Nicolas Van Vooren')

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_evidence_is_filed(self) -> None:
        checkout = SHIPPED.parent.parent
        for grant in json.loads(SHIPPED.read_text())['permissions']:
            assert (checkout / grant['evidence']).is_file(), grant['id']

    @pytest.mark.xfail(strict=True, reason='permissions not yet')
    def test_other_sources_get_no_grant(self,
                                        policy: LicensePolicy) -> None:
        assert policy.permission('mycologia', 'CC-BY-NC-ND-3.0-FR') is None
