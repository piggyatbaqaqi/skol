"""
Unit tests for OpenLibraryIngestor.

Fixtures are trimmed from real replies fetched 2026-12-08 for Elias
Magnus Fries: Open Library author records OL158825A and OL7281580A,
*Hymenomycetes Europaei* (work OL1487037W, edition OL23439660M, IA
hymenomyceteseu00friegoog, Harvard's copy) and *Epicrisis systematis
mycologici* (work OL42996052W, edition OL58575715M, IA b29286864, the
Wellcome Library's copy).  Field names and values are the APIs'.
"""

import copy
import hashlib
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock
from urllib.parse import parse_qsl, urlsplit
from uuid import NAMESPACE_URL, uuid5

import pytest

from .licenses import LicensePolicy
from .mock_database import MockDatabase
from .openlibrary import OpenLibraryIngestor

# Bare skeleton until the implementation lands (CLAUDE.md: TDD, xfail
# at head).  raises= keeps a broken test from hiding as an xfail.
pytestmark = pytest.mark.xfail(
    raises=NotImplementedError, strict=True,
    reason='OpenLibraryIngestor is a skeleton')

FRIES = 'OL158825A'
FRIES_2 = 'OL7281580A'

MINI_POLICY: Dict[str, Any] = {
    'version': 1,
    'licenses': [
        {'id': 'public-domain', 'approved': True,
         'strings': ['NOT_IN_COPYRIGHT'], 'urls': []},
        {'id': 'unspecified', 'approved': False,
         'strings': ['', 'Not specified'], 'urls': []},
    ],
    'creative_commons': {'by': True, 'by-nc-sa': True, 'by-nd': False},
    'public_domain_by_date': {
        'id': 'public-domain-by-date', 'years': 95,
        'overrides': ['unspecified', 'no-known-copyright', 'unrecognised']},
}

PDF_BYTES = b'%PDF-1.4\n% fake scan\n'
PDF_MD5 = hashlib.md5(PDF_BYTES).hexdigest()

HYMENO_IA = 'hymenomyceteseu00friegoog'
HYMENO_PDF = f'https://archive.org/download/{HYMENO_IA}/{HYMENO_IA}.pdf'
EPICRISIS_IA = 'b29286864'
EPICRISIS_PDF = (f'https://archive.org/download/{EPICRISIS_IA}/'
                 f'{EPICRISIS_IA}.pdf')

AUTHOR_FRIES: Dict[str, Any] = {
    'name': 'Elias Magnus Fries',
    'personal_name': 'Elias Magnus Fries',
    'birth_date': '1794', 'death_date': '1878',
    'key': '/authors/OL158825A',
}

AUTHOR_FRIES_2: Dict[str, Any] = {
    'name': 'Elias Fries', 'birth_date': '1794', 'death_date': '1878',
    'key': '/authors/OL7281580A',
}

WORK_HYMENO: Dict[str, Any] = {
    'title': 'Hymenomycetes europaei sive epicriseos systematis mycologici',
    'key': '/works/OL1487037W',
    'authors': [{'author': {'key': '/authors/OL158825A'}}],
}

WORK_ELENCHUS: Dict[str, Any] = {
    'title': 'Elenchus fungorum',
    'key': '/works/OL1487052W',
    'authors': [{'author': {'key': '/authors/OL158825A'}}],
}

WORK_SYSTEMA: Dict[str, Any] = {
    'title': 'Systema mycologicum',
    'key': '/works/OL1487053W',
    'authors': [{'author': {'key': '/authors/OL158825A'}}],
}

WORK_EPICRISIS: Dict[str, Any] = {
    'title': 'Epicrisis systematis mycologici, seu synopsis hymenomycetum',
    'key': '/works/OL42996052W',
    'authors': [{'author': {'key': '/authors/OL7281580A'}}],
}

EDITION_HYMENO: Dict[str, Any] = {
    'key': '/books/OL23439660M',
    'title': ('Hymenomycetes europaei sive epicriseos systematis '
              'mycologici: sive ...'),
    'publishers': ['Typis descripsit ed. Berling'],
    'publish_date': '1874',
    'languages': [{'key': '/languages/lat'}],
    'ocaid': HYMENO_IA,
    'authors': [{'key': '/authors/OL158825A'}],
    'works': [{'key': '/works/OL1487037W'}],
    'number_of_pages': 755,
}

EDITION_EPICRISIS: Dict[str, Any] = {
    'key': '/books/OL58575715M',
    'title': 'Epicrisis systematis mycologici, seu synopsis hymenomycetum',
    'full_title': ('Epicrisis systematis mycologici, seu synopsis '
                   'hymenomycetum'),
    'publishers': ['Typ. Acad'],
    'publish_places': ['Upsala'],
    'publish_date': '1836',
    'languages': [{'key': '/languages/lat'}],
    'ocaid': EPICRISIS_IA,
    'authors': [{'key': '/authors/OL7281580A'}],
    'works': [{'key': '/works/OL42996052W'}],
}

# An edition record with no scan (most of Fries's editions).
EDITION_ELENCHUS: Dict[str, Any] = {
    'key': '/books/OL7104416M',
    'title': 'Elenchus fungorum',
    'publish_date': '1828',
    'works': [{'key': '/works/OL1487052W'}],
}

EDITION_SYSTEMA_1: Dict[str, Any] = {
    'key': '/books/OL23284473M', 'title': 'Systema mycologicum',
    'publish_date': '1821', 'ocaid': 'systemamycologic01frie',
    'works': [{'key': '/works/OL1487053W'}],
}

# A second edition record naming the same scan.
EDITION_SYSTEMA_1B: Dict[str, Any] = dict(
    EDITION_SYSTEMA_1, key='/books/OL24986157M')


def _ia(identifier: str, /, md5: str = PDF_MD5,
        **metadata: Any) -> Dict[str, Any]:
    """An archive.org metadata reply for a scan with a public PDF."""
    return {
        'metadata': {**metadata, 'identifier': identifier},
        'files': [
            {'name': f'{identifier}_djvu.txt', 'md5': 'f' * 32},
            {'name': f'{identifier}.pdf', 'md5': md5},
        ],
    }


# Trimmed from archive.org/metadata/hymenomyceteseu00friegoog.
IA_HYMENO = _ia(HYMENO_IA, md5='8ba1b1c67af7014efc67aca3ee622647',
                title=('Hymenomycetes europaei : sive, Epicriseos '
                       'systematis mycologici'),
                date='1874', contributor='Harvard University',
                scandate='20080201', imagecount='773',
                **{'possible-copyright-status': 'NOT_IN_COPYRIGHT'})

# Trimmed from archive.org/metadata/b29286864: no rights statement.
IA_EPICRISIS = _ia(EPICRISIS_IA, md5='9125f9576b701eb52d88669b3284c058',
                   date='1836', contributor='Wellcome Library',
                   scanningcenter='euston', scandate='20240918023540',
                   imagecount='640')


class NotJson:
    """A 200 reply whose body is not JSON."""


class FakeHttp:
    """
    Stands in for RateLimitedHttpClient.get.

    Routes are keyed by host and path, with ``@<offset>`` appended for a
    non-zero ``offset`` query parameter (from the URL or ``params``).
    A route's value is a dict or list (JSON), bytes (a body), NotJson,
    an int (that HTTP status) or an exception (raised).  Unrouted URLs
    are 404.
    """

    def __init__(self, routes: Dict[str, Any]) -> None:
        self.routes = routes
        self.calls: List[str] = []

    @staticmethod
    def key(url: str, params: Optional[Dict[str, Any]] = None) -> str:
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query))
        query.update({k: str(v) for k, v in (params or {}).items()})
        key = parts.netloc + parts.path
        if int(query.get('offset', 0) or 0):
            key += f"@{query['offset']}"
        return key

    def get(self, url: str, params: Optional[Dict[str, Any]] = None,
            **kwargs: Any) -> Any:
        key = self.key(url, params)
        self.calls.append(key)
        value = self.routes.get(key, 404)
        if isinstance(value, Exception):
            raise value
        response = MagicMock()
        response.status_code = value if isinstance(value, int) else 200
        if isinstance(value, (dict, list)):
            response.json.return_value = value
            response.content = b'{}'
        else:
            response.json.side_effect = ValueError('not JSON')
            response.content = value if isinstance(value, bytes) else b''
        return response


OL = 'openlibrary.org'


def _routes() -> Dict[str, Any]:
    """Fries's two author records and their works, editions and scans."""
    return {
        f'{OL}/authors/{FRIES}.json': AUTHOR_FRIES,
        f'{OL}/authors/{FRIES_2}.json': AUTHOR_FRIES_2,
        f'{OL}/authors/{FRIES}/works.json': {
            'links': {'next': f'/authors/{FRIES}/works.json'
                              f'?limit=100&offset=100'},
            'size': 3, 'entries': [WORK_HYMENO, WORK_ELENCHUS]},
        f'{OL}/authors/{FRIES}/works.json@100': {
            'links': {}, 'size': 3, 'entries': [WORK_SYSTEMA]},
        f'{OL}/authors/{FRIES_2}/works.json': {
            'links': {}, 'size': 2,
            'entries': [WORK_EPICRISIS, WORK_HYMENO]},
        f'{OL}/works/OL1487037W/editions.json': {
            'links': {}, 'size': 1, 'entries': [EDITION_HYMENO]},
        f'{OL}/works/OL1487052W/editions.json': {
            'links': {}, 'size': 1, 'entries': [EDITION_ELENCHUS]},
        f'{OL}/works/OL1487053W/editions.json': {
            'links': {}, 'size': 2,
            'entries': [EDITION_SYSTEMA_1, EDITION_SYSTEMA_1B]},
        f'{OL}/works/OL42996052W/editions.json': {
            'links': {}, 'size': 1, 'entries': [EDITION_EPICRISIS]},
        f'archive.org/metadata/{HYMENO_IA}': _ia(
            HYMENO_IA, **IA_HYMENO['metadata']),
        f'archive.org/metadata/{EPICRISIS_IA}': _ia(
            EPICRISIS_IA, **IA_EPICRISIS['metadata']),
        f'archive.org/download/{HYMENO_IA}/{HYMENO_IA}.pdf': PDF_BYTES,
        f'archive.org/download/{EPICRISIS_IA}/{EPICRISIS_IA}.pdf':
            PDF_BYTES,
    }


def _make(routes: Optional[Dict[str, Any]] = None,
          **overrides: Any) -> OpenLibraryIngestor:
    robot_parser = overrides.pop('robot_parser', None)
    if robot_parser is None:
        robot_parser = MagicMock()
        robot_parser.can_fetch.return_value = True
    defaults: Dict[str, Any] = dict(
        db=overrides.pop('db', MockDatabase()),
        user_agent='test-agent',
        robot_parser=robot_parser,
        verbosity=0,
        author_ids=[FRIES],
        license_policy=overrides.pop(
            'license_policy', LicensePolicy(MINI_POLICY)),
        http_client=FakeHttp(routes if routes is not None else _routes()),
    )
    defaults.update(overrides)
    return OpenLibraryIngestor(**defaults)


def _calls(ing: OpenLibraryIngestor) -> List[str]:
    calls: List[str] = ing.http_client.calls  # type: ignore[attr-defined]
    return calls


# ---------------------------------------------------------------------------


class TestNormalizeId:
    @pytest.mark.parametrize('raw', [
        'OL158825A', '/authors/OL158825A',
        'https://openlibrary.org/authors/OL158825A',
        'https://openlibrary.org/authors/OL158825A/Elias_Magnus_Fries',
        ' OL158825A '])
    def test_author_forms(self, raw: str) -> None:
        assert OpenLibraryIngestor.normalize_id(raw, 'A') == 'OL158825A'

    def test_work(self) -> None:
        assert OpenLibraryIngestor.normalize_id(
            '/works/OL1487037W', 'W') == 'OL1487037W'

    def test_edition(self) -> None:
        assert OpenLibraryIngestor.normalize_id(
            'https://openlibrary.org/books/OL23439660M', 'M') == 'OL23439660M'

    @pytest.mark.parametrize('raw,kind', [
        ('OL1487037W', 'A'), ('OL158825A', 'W'), ('158825', 'A'),
        ('', 'A'), ('OLxA', 'A')])
    def test_rejects(self, raw: str, kind: str) -> None:
        with pytest.raises(ValueError):
            OpenLibraryIngestor.normalize_id(raw, kind)


class TestConstruction:
    def test_defaults(self) -> None:
        ing = _make()
        assert ing.author_ids == [FRIES]
        assert ing.work_ids is None
        assert ing.limit is None and ing.dry_run is False

    def test_ids_are_normalized(self) -> None:
        ing = _make(author_ids=['/authors/OL158825A', FRIES_2],
                    work_ids=['/works/OL1487037W', 'OL42996052W'])
        assert ing.author_ids == [FRIES, FRIES_2]
        assert ing.work_ids == {'OL1487037W', 'OL42996052W'}

    def test_needs_an_author(self) -> None:
        with pytest.raises(ValueError, match='author'):
            _make(author_ids=[])

    def test_author_ids_is_required(self) -> None:
        with pytest.raises(ValueError, match='author'):
            _make(author_ids=None)

    def test_rejects_a_bad_work_id(self) -> None:
        with pytest.raises(ValueError):
            _make(work_ids=['OL158825A'])

    def test_default_policy_is_the_shipped_one(self) -> None:
        ing = _make(license_policy=None)
        assert isinstance(ing.license_policy, LicensePolicy)
        assert ing.license_policy.is_approved('public-domain')


class TestApi:
    def test_returns_the_reply(self) -> None:
        ing = _make()
        assert ing.api(f'/authors/{FRIES}.json') == AUTHOR_FRIES
        assert _calls(ing) == [f'{OL}/authors/{FRIES}.json']

    def test_robots_denial(self) -> None:
        robot_parser = MagicMock()
        robot_parser.can_fetch.return_value = False
        ing = _make(robot_parser=robot_parser)
        assert ing.api(f'/authors/{FRIES}.json') is None
        assert _calls(ing) == []

    @pytest.mark.parametrize('value', [
        ConnectionError('boom'), 500, NotJson(), ['a', 'list']])
    def test_failures_are_none(self, value: Any) -> None:
        ing = _make({f'{OL}/authors/{FRIES}.json': value})
        assert ing.api(f'/authors/{FRIES}.json') is None

    def test_unrouted_is_none(self) -> None:
        assert _make({}).api('/authors/OL1A.json') is None


class TestPaging:
    def test_author_works_follows_next(self) -> None:
        ing = _make()
        works = list(ing.author_works(FRIES))
        assert [w['key'] for w in works] == [
            '/works/OL1487037W', '/works/OL1487052W', '/works/OL1487053W']
        assert _calls(ing) == [f'{OL}/authors/{FRIES}/works.json',
                               f'{OL}/authors/{FRIES}/works.json@100']

    def test_stops_at_a_failed_page(self) -> None:
        routes = _routes()
        routes[f'{OL}/authors/{FRIES}/works.json@100'] = 503
        works = list(_make(routes).author_works(FRIES))
        assert len(works) == 2

    def test_first_page_failure_yields_nothing(self) -> None:
        assert list(_make({}).author_works(FRIES)) == []

    def test_work_editions(self) -> None:
        editions = list(_make().work_editions('OL1487053W'))
        assert [e['key'] for e in editions] == [
            '/books/OL23284473M', '/books/OL24986157M']


class TestAuthorName:
    def test_name_is_cached(self) -> None:
        ing = _make()
        assert ing.author_name(FRIES) == 'Elias Magnus Fries'
        assert ing.author_name(FRIES) == 'Elias Magnus Fries'
        assert _calls(ing) == [f'{OL}/authors/{FRIES}.json']

    def test_failure_is_none(self) -> None:
        assert _make({}).author_name(FRIES) is None


class TestScans:
    def test_editions_with_a_scan_once_each(self) -> None:
        ing = _make(author_ids=[FRIES, FRIES_2])
        found = [(w['key'], e['ocaid']) for w, e in ing.scans()]
        assert found == [
            ('/works/OL1487037W', HYMENO_IA),
            ('/works/OL1487053W', 'systemamycologic01frie'),
            ('/works/OL42996052W', EPICRISIS_IA),
        ]

    def test_shared_work_editions_fetched_once(self) -> None:
        ing = _make(author_ids=[FRIES, FRIES_2])
        list(ing.scans())
        assert _calls(ing).count(
            f'{OL}/works/OL1487037W/editions.json') == 1

    def test_work_ids_skip_without_fetching(self) -> None:
        ing = _make(author_ids=[FRIES, FRIES_2],
                    work_ids=['OL42996052W'])
        found = [e['ocaid'] for _, e in ing.scans()]
        assert found == [EPICRISIS_IA]
        assert not any('/works/OL1487037W' in c for c in _calls(ing))

    def test_lazy(self) -> None:
        ing = _make(author_ids=[FRIES, FRIES_2])
        next(ing.scans())
        assert not any(FRIES_2 in c for c in _calls(ing))


class TestIaRecord:
    def test_reply(self) -> None:
        reply = _make().ia_record(HYMENO_IA)
        assert reply is not None
        assert reply['metadata']['contributor'] == 'Harvard University'

    @pytest.mark.parametrize('value', [ConnectionError('x'), 500, NotJson()])
    def test_failure_is_none(self, value: Any) -> None:
        ing = _make({f'archive.org/metadata/{HYMENO_IA}': value})
        assert ing.ia_record(HYMENO_IA) is None


class TestUnavailableReason:
    def test_public_scan(self) -> None:
        assert OpenLibraryIngestor.unavailable_reason(
            IA_HYMENO, HYMENO_IA) is None

    def test_no_such_item(self) -> None:
        assert OpenLibraryIngestor.unavailable_reason({}, HYMENO_IA)

    @pytest.mark.parametrize('flag', ['true', True])
    def test_lending_item(self, flag: Any) -> None:
        reply = copy.deepcopy(IA_HYMENO)
        reply['metadata']['access-restricted-item'] = flag
        reason = OpenLibraryIngestor.unavailable_reason(reply, HYMENO_IA)
        assert reason and 'restricted' in reason

    def test_no_pdf(self) -> None:
        reply = copy.deepcopy(IA_HYMENO)
        reply['files'] = [f for f in reply['files']
                          if not f['name'].endswith('.pdf')]
        reason = OpenLibraryIngestor.unavailable_reason(reply, HYMENO_IA)
        assert reason and 'PDF' in reason

    def test_private_pdf(self) -> None:
        reply = copy.deepcopy(IA_HYMENO)
        for entry in reply['files']:
            entry['private'] = 'true'
        assert OpenLibraryIngestor.unavailable_reason(reply, HYMENO_IA)

    def test_derivative_pdf_does_not_count(self) -> None:
        reply = copy.deepcopy(IA_HYMENO)
        reply['files'] = [{'name': f'{HYMENO_IA}_text.pdf', 'md5': 'a'}]
        assert OpenLibraryIngestor.unavailable_reason(reply, HYMENO_IA)


class TestEditionYear:
    @pytest.mark.parametrize('date,year', [
        ('1874', 1874), ('May 1836', 1836), ('1836-1838', 1836),
        ('[1828]', 1828)])
    def test_publish_date(self, date: str, year: int) -> None:
        assert OpenLibraryIngestor.edition_year(
            {'publish_date': date}) == year

    def test_falls_back_to_ia_date(self) -> None:
        assert OpenLibraryIngestor.edition_year(
            {}, IA_EPICRISIS['metadata']) == 1836

    def test_none(self) -> None:
        assert OpenLibraryIngestor.edition_year(
            {'publish_date': 'n.d.'}, {}) is None


class TestScanLicense:
    def test_not_in_copyright(self) -> None:
        verdict = _make().scan_license(EDITION_HYMENO,
                                       IA_HYMENO['metadata'])
        assert verdict == ('public-domain', 'NOT_IN_COPYRIGHT', True)

    def test_unstated_old_work_is_public_domain_by_date(self) -> None:
        verdict = _make().scan_license(EDITION_EPICRISIS,
                                       IA_EPICRISIS['metadata'])
        assert verdict == ('public-domain-by-date', None, True)

    def test_unstated_undated_is_not_approved(self) -> None:
        verdict = _make().scan_license({}, {})
        assert verdict == ('unspecified', None, False)

    def test_licenseurl_comes_first(self) -> None:
        meta = dict(IA_HYMENO['metadata'],
                    licenseurl='https://creativecommons.org/licenses/'
                               'by-nd/4.0/')
        license_id, raw, approved = _make().scan_license(
            EDITION_HYMENO, meta)
        assert raw is not None and 'by-nd' in raw
        assert approved is False


class TestPdfUrl:
    def test_is_the_url_bhl_stores(self) -> None:
        assert _make().pdf_url(HYMENO_IA) == HYMENO_PDF


class TestEditionDoc:
    def test_hymenomycetes(self) -> None:
        ing = _make()
        doc = ing.edition_doc(WORK_HYMENO, EDITION_HYMENO, IA_HYMENO,
                              ('public-domain', 'NOT_IN_COPYRIGHT', True))
        expected = {
            'title': ('Hymenomycetes europaei sive epicriseos systematis '
                      'mycologici: sive ...'),
            'author': 'Elias Magnus Fries',
            'year': '1874',
            'publish_date': '1874',
            'publisher': 'Typis descripsit ed. Berling',
            'publisher_place': None,
            'language': 'lat',
            'itemtype': 'volume',
            'ol_work_id': 'OL1487037W',
            'ol_edition_id': 'OL23439660M',
            'ia_identifier': HYMENO_IA,
            'pdf_url': HYMENO_PDF,
            'url': 'https://openlibrary.org/books/OL23439660M',
            'human_url': 'https://openlibrary.org/books/OL23439660M',
            'source': 'openlibrary',
            'license_id': 'public-domain',
            'license_raw': 'NOT_IN_COPYRIGHT',
            'ia_contributor': 'Harvard University',
            'ia_scan_date': '20080201',
            'ia_image_count': 773,
            'ia_pdf_md5': '8ba1b1c67af7014efc67aca3ee622647',
        }
        assert doc == expected

    def test_full_title_and_place(self) -> None:
        ing = _make(author_ids=[FRIES_2])
        doc = ing.edition_doc(
            WORK_EPICRISIS, EDITION_EPICRISIS, IA_EPICRISIS,
            ('public-domain-by-date', None, True))
        assert doc['title'] == EDITION_EPICRISIS['full_title']
        assert doc['publisher_place'] == 'Upsala'
        assert doc['author'] == 'Elias Fries'
        assert doc['ia_scanning_center'] == 'euston'
        assert doc['ia_scan_date'] == '2024-09-18T02:35:40'

    def test_title_and_subtitle(self) -> None:
        edition = dict(EDITION_HYMENO, title='Systema mycologicum',
                       subtitle='sistens fungorum ordines')
        doc = _make().edition_doc(WORK_HYMENO, edition, IA_HYMENO,
                                  ('public-domain', None, True))
        assert doc['title'] == ('Systema mycologicum: sistens fungorum '
                                'ordines')

    def test_author_falls_back_to_the_work(self) -> None:
        edition = {k: v for k, v in EDITION_HYMENO.items()
                   if k != 'authors'}
        doc = _make().edition_doc(WORK_HYMENO, edition, IA_HYMENO,
                                  ('public-domain', None, True))
        assert doc['author'] == 'Elias Magnus Fries'

    def test_several_publishers_and_languages(self) -> None:
        edition = dict(EDITION_HYMENO,
                       publishers=['Berling', 'Gleerup'],
                       languages=[{'key': '/languages/lat'},
                                  {'key': '/languages/swe'}])
        doc = _make().edition_doc(WORK_HYMENO, edition, IA_HYMENO,
                                  ('public-domain', None, True))
        assert doc['publisher'] == 'Berling; Gleerup'
        assert doc['language'] == 'lat; swe'


class TestIngestEdition:
    def test_stores_the_scan(self) -> None:
        db = MockDatabase()
        ing = _make(db=db)
        assert ing._ingest_edition(WORK_HYMENO, EDITION_HYMENO) is True
        doc_id = uuid5(NAMESPACE_URL, HYMENO_PDF).hex
        doc = db[doc_id]
        assert doc['ol_edition_id'] == 'OL23439660M'
        assert doc['license_id'] == 'public-domain'
        assert 'create_time' in doc
        assert db.attachments[doc_id]['article.pdf']['size'] == len(
            PDF_BYTES)

    def test_already_stored_is_not_downloaded(self) -> None:
        ing = _make()
        ing._is_url_ingested = MagicMock(  # type: ignore[method-assign]
            return_value=True)
        assert ing._ingest_edition(WORK_HYMENO, EDITION_HYMENO) is False
        assert not any('download' in c for c in _calls(ing))

    def test_lending_item_is_skipped(self) -> None:
        routes = _routes()
        reply = copy.deepcopy(routes[f'archive.org/metadata/{HYMENO_IA}'])
        reply['metadata']['access-restricted-item'] = 'true'
        routes[f'archive.org/metadata/{HYMENO_IA}'] = reply
        ing = _make(routes)
        assert ing._ingest_edition(WORK_HYMENO, EDITION_HYMENO) is False
        assert not any('download' in c for c in _calls(ing))

    def test_ia_metadata_failure_is_skipped(self) -> None:
        routes = _routes()
        routes[f'archive.org/metadata/{HYMENO_IA}'] = 500
        assert _make(routes)._ingest_edition(
            WORK_HYMENO, EDITION_HYMENO) is False

    def test_unapproved_licence_is_skipped(self) -> None:
        routes = _routes()
        reply = copy.deepcopy(routes[f'archive.org/metadata/{HYMENO_IA}'])
        reply['metadata']['licenseurl'] = (
            'https://creativecommons.org/licenses/by-nd/4.0/')
        routes[f'archive.org/metadata/{HYMENO_IA}'] = reply
        ing = _make(routes)
        assert ing._ingest_edition(WORK_HYMENO, EDITION_HYMENO) is False
        assert not any('download' in c for c in _calls(ing))

    def test_dry_run_downloads_and_writes_nothing(self) -> None:
        db = MockDatabase()
        ing = _make(db=db, dry_run=True)
        assert ing._ingest_edition(WORK_HYMENO, EDITION_HYMENO) is True
        assert not any('download' in c for c in _calls(ing))
        assert db.documents == {}

    @pytest.mark.parametrize('value', [404, ConnectionError('x'),
                                       b'<html>not a pdf</html>'])
    def test_bad_download_is_skipped(self, value: Any) -> None:
        routes = _routes()
        routes[f'archive.org/download/{HYMENO_IA}/{HYMENO_IA}.pdf'] = value
        db = MockDatabase()
        assert _make(routes, db=db)._ingest_edition(
            WORK_HYMENO, EDITION_HYMENO) is False
        assert db.documents == {}

    def test_md5_mismatch_is_skipped(self) -> None:
        routes = _routes()
        routes[f'archive.org/metadata/{HYMENO_IA}'] = _ia(
            HYMENO_IA, md5='0' * 32, **IA_HYMENO['metadata'])
        db = MockDatabase()
        assert _make(routes, db=db)._ingest_edition(
            WORK_HYMENO, EDITION_HYMENO) is False
        assert db.documents == {}


class TestIngest:
    def test_stores_each_public_scan(self) -> None:
        db = MockDatabase()
        ing = _make(db=db, author_ids=[FRIES, FRIES_2])
        ing.ingest()
        stored = {d['ia_identifier'] for d in db.documents.values()}
        # systemamycologic01frie has no IA metadata route: skipped.
        assert stored == {HYMENO_IA, EPICRISIS_IA}

    def test_limit_counts_stored_scans(self) -> None:
        db = MockDatabase()
        ing = _make(db=db, author_ids=[FRIES, FRIES_2], limit=1)
        ing.ingest()
        assert len(db.documents) == 1
        assert not any(FRIES_2 in c for c in _calls(ing))

    def test_work_ids(self) -> None:
        db = MockDatabase()
        _make(db=db, author_ids=[FRIES, FRIES_2],
              work_ids=['OL42996052W']).ingest()
        assert {d['ia_identifier'] for d in db.documents.values()} == {
            EPICRISIS_IA}


class TestStore:
    def test_id_timestamps_and_attachment(self) -> None:
        db = MockDatabase()
        ing = _make(db=db)
        doc: Dict[str, Any] = {'pdf_url': HYMENO_PDF, 'title': 'x'}
        ing._store(doc, PDF_BYTES)
        doc_id = uuid5(NAMESPACE_URL, HYMENO_PDF).hex
        assert db[doc_id]['title'] == 'x'
        assert 'create_time' in db[doc_id]
        assert 'modification_time' in db[doc_id]
        assert db.attachments[doc_id]['article.pdf']['content_type'] == (
            'application/pdf')
