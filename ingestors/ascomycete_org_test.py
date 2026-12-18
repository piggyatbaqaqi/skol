"""
Unit tests for AscomyceteOrgIngestor (Trello 703uNmmA).

Fixtures are trimmed copies of real responses fetched 2026-12-18:
article pages art-0300 (open access, Vol. 12 (3), 2020), art-0449
(under embargo, Vol. 18 ()) and art-0451 (no such article: HTTP 200
with an empty page), and the DataCite record for 10.25664/art-0300.
"""

import copy
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock
from uuid import NAMESPACE_URL, uuid5

import pytest
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from .ascomycete_org import AscomyceteOrgIngestor  # noqa: E402
from .fake_couchdb import FakeDatabase  # noqa: E402
from .licenses import LicensePolicy  # noqa: E402
from .publications import PublicationRegistry  # noqa: E402

NOT_YET = 'ascomycete.org ingestor not yet'

URL_300 = 'https://ascomycete.org/Journal/Article/art-0300'
URL_449 = 'https://ascomycete.org/Journal/Article/art-0449'
DOI_URL_300 = 'https://doi.org/10.25664/art-0300'
PDF_TARGET = 'dnn$ctr526$ViewDNNArticle$ctl05$ctl00$ctl02'
PDF_BYTES = b'%PDF-1.4\n% Ascomycete.org 12-03\n%%EOF\n'


def _attached(rows: List[Tuple[str, str]]) -> str:
    """The "Attached Files" table with one postback link per row."""
    cells = ''.join(
        f"""<tr><td><div class='div-table'><div class='div-table-row'>
<div class='div-table-col'><em class="fa fa-download"></em>&nbsp;&nbsp;
<a class="Normal" href="javascript:__doPostBack(&#39;{target}&#39;,&#39;&#39;)"
>{text}</a></div></div></div></td></tr>"""
        for target, text in rows)
    return f"""<div><div><span class="SubHead">Attached Files:</span>
<table id="dnn_ctr526_ViewDNNArticle_ctl05" cellspacing="0">{cells}
</table></div></div>"""


def _page(action: str, keywords: str, title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html><head><title>{title}</title>
<meta name="keywords" content="{keywords}" />
<meta property="og:title" content="{title}" />
</head><body>
<form method="post" action="{action}" id="Form"
 enctype="multipart/form-data">
<input type="hidden" name="__EVENTTARGET" id="__EVENTTARGET" value="" />
<input type="hidden" name="__EVENTARGUMENT" id="__EVENTARGUMENT" value="" />
<input type="hidden" name="__VIEWSTATE" id="__VIEWSTATE" value="vs-abc" />
<input type="hidden" name="__VIEWSTATEGENERATOR"
 id="__VIEWSTATEGENERATOR" value="CA0B0334" />
<input type="hidden" name="__VIEWSTATEENCRYPTED"
 id="__VIEWSTATEENCRYPTED" value="" />
<input type="hidden" name="__EVENTVALIDATION" id="__EVENTVALIDATION"
 value="ev-xyz" />
<input name="__RequestVerificationToken" type="hidden" value="tok-123" />
<input type="text" name="dnn$dnnSearch$txtSearch" value="" />
<div class="DnnModule DnnModule-DNNArticle-ArticleView DnnModule-526">
<div class="Container">
<div class="H3TitleContainer ctrFont"> <h1><span
 id="dnn_ctr526_dnnTITLE_titleLabel" class="Head">{title}</span></h1></div>
<div class="CntPadding H3ContentContainer">
{body}
</div></div></div>
</form></body></html>"""


TITLE_300 = ('Prima segnalazione di Donadinia helvelloides (Pezizales, '
             'Sarcosomataceae) in Italia')

PAGE_300 = _page(
    '/Journal/Article/art-0300',
    'Pezizales, Sarcosomataceae, Donadinia',
    TITLE_300,
    """<span class="SubHead"><strong>Saitta S., Carbone M.</strong></span>
<p>Vol. 12 (3) – 15 June 2020</p>

<p>doi: 10.25664/art-0300</p>
<p><em class="fa fa-unlock"></em> Open Access</p>
<p> </p>
<p><strong>Abstract:</strong> Donadinia helvelloides is recorded for the
first time in Italy based on collections made in Sicily.</p>
<hr />
<p>Donadinia helvelloides (Donadini, Berthet &amp; Astier) Bellem. viene
descritta dalla Francia […]</p>
<hr />
""" + _attached([
        (PDF_TARGET, 'AscomyceteOrg 12-03 67-73.pdf'),
        ('dnn$ctr526$ViewDNNArticle$ctl05$ctl01$ctl02',
         'Citation BibTex format (.bib)'),
        ('dnn$ctr526$ViewDNNArticle$ctl05$ctl02$ctl02',
         'Citation RIS format (.ris)'),
    ]))

PAGE_449 = _page(
    '/Journal/Article/art-0449',
    'Xylariales, Spilobolus',
    'Réhabilitation du genre Spilobolus Link (Xylariales) et description '
    'de S. alpigenus (Fuckel) comb. nov.',
    """<span class="SubHead"><strong>Mombert A., Moreau P.A.</strong></span>
<p>Vol. 18 () – 08 December 2026</p>

<p>doi: 10.25664/art-0449</p>
<p><em class="fa fa-lock"></em> Only for subscribers</p>
<p> </p>
<p><strong>Abstract:</strong> As the genus name Amphisphaerella is
illegitimate, we reinstate the genus Spilobolus Link.</p>
<hr />
""" + _attached([
        # Under embargo the bib and ris links move up to ctl00/ctl01.
        ('dnn$ctr526$ViewDNNArticle$ctl05$ctl00$ctl02',
         'Citation BibTex format (.bib)'),
        ('dnn$ctr526$ViewDNNArticle$ctl05$ctl01$ctl02',
         'Citation RIS format (.ris)'),
    ]))

# art-0451 on 2026-12-18: no such article, but HTTP 200.
PAGE_MISSING = """<!DOCTYPE html>
<html><head><title>
</title></head><body><form method="post" action="/Journal/Article/art-0451"
 id="Form"><div id="dnn_ContentPane" class="DNNEmptyPane"></div>
</form></body></html>"""

DATACITE_300: Dict[str, Any] = {
    'doi': '10.25664/art-0300',
    'creators': [
        {'name': 'Saitta, Salvatore', 'nameType': 'Personal',
         'givenName': 'Salvatore', 'familyName': 'Saitta',
         'affiliation': []},
        {'name': 'Carbone, Matteo', 'nameType': 'Personal',
         'givenName': 'Matteo', 'familyName': 'Carbone', 'affiliation': []},
    ],
    'titles': [
        {'lang': 'it', 'title': TITLE_300},
        {'lang': 'en', 'title': 'First report of Donadinia helvelloides '
                                '(Pezizales, Sarcosomataceae) in Italy',
         'titleType': 'TranslatedTitle'},
    ],
    'publicationYear': 2020,
    'dates': [{'date': '2020-06-15', 'dateType': 'Issued'}],
    'container': {'type': 'Series', 'identifier': '2100-0840',
                  'identifierType': 'EISSN'},
    'language': 'it',
    'rightsList': [
        {'lang': 'fr', 'rights': 'Creative Commons BY-NC-ND 3.0 FR',
         'rightsUri': 'https://creativecommons.org/licenses/by-nc-nd/3.0/fr'},
    ],
}

# A policy without Ascomycete.org's grant.
NO_GRANT: Dict[str, Any] = {
    'version': 1,
    'licenses': [{'id': 'unspecified', 'approved': False,
                  'strings': ['', 'Other'], 'urls': []}],
    'creative_commons': {'by': True, 'by-nc': True, 'by-nc-nd': False},
}


class FakeResponse:
    """Just enough of requests.Response."""

    def __init__(self, status_code: int = 200, content: bytes = b'',
                 headers: Optional[Dict[str, str]] = None) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.text = content.decode('utf-8', 'replace')

    def json(self) -> Any:
        return json.loads(self.content)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')


class FakeHttp:
    """Routes GETs by URL; answers every POST with ``post_reply``.
    Records each call as (method, url, kwargs)."""

    def __init__(self, gets: Dict[str, FakeResponse],
                 post_reply: Optional[FakeResponse] = None) -> None:
        self.gets = gets
        self.post_reply = post_reply or FakeResponse(
            200, PDF_BYTES, {'Content-Type': 'application/pdf'})
        self.calls: List[Tuple[str, str, Dict[str, Any]]] = []
        self.last_fetch_time: Optional[float] = None
        # Raised by every GET, as a dropped connection would be.
        self.get_error: Optional[Exception] = None

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(('GET', url, kwargs))
        if self.get_error is not None:
            raise self.get_error
        return self.gets.get(url, FakeResponse(404))

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(('POST', url, kwargs))
        return self.post_reply

    def urls(self, method: str) -> List[str]:
        return [url for m, url, _ in self.calls if m == method]


def _html(page: str) -> FakeResponse:
    return FakeResponse(200, page.encode('utf-8'),
                        {'Content-Type': 'text/html; charset=utf-8'})


def _json(record: Dict[str, Any]) -> FakeResponse:
    return FakeResponse(200, json.dumps(record).encode('utf-8'),
                        {'Content-Type': 'application/vnd.datacite.'
                                         'datacite+json'})


def _site(overrides: Optional[Dict[str, FakeResponse]] = None
          ) -> Dict[str, FakeResponse]:
    """GET routes for art-0300 (open) and art-0449 (embargoed), with
    ``overrides`` by URL."""
    gets = {URL_300: _html(PAGE_300), DOI_URL_300: _json(DATACITE_300),
            URL_449: _html(PAGE_449)}
    gets.update(overrides or {})
    return gets


def _make(http: Optional[FakeHttp] = None,
          db: Optional[FakeDatabase] = None,
          **overrides: Any) -> AscomyceteOrgIngestor:
    robot_parser = overrides.pop('robot_parser', None)
    if robot_parser is None:
        robot_parser = MagicMock()
        robot_parser.can_fetch.return_value = True
    args: Dict[str, Any] = dict(
        db=db if db is not None else FakeDatabase('skol_dev'),
        user_agent='test-agent',
        robot_parser=robot_parser,
        verbosity=0,
        http_client=http if http is not None else FakeHttp(_site()),
    )
    args.update(overrides)
    return AscomyceteOrgIngestor(**args)


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, 'html.parser')


def _doc_id(url: str) -> str:
    return uuid5(NAMESPACE_URL, url).hex


class TestConstruction:
    def test_defaults(self) -> None:
        ing = _make()
        assert ing.first == 1
        assert ing.max_missing == 10
        assert ing.base_url == 'https://ascomycete.org'
        assert ing.limit is None
        assert ing.dry_run is False

    def test_default_policy_is_the_shipped_one(self) -> None:
        assert _make().license_policy.permission(
            'ascomycete-org', 'CC-BY-NC-ND-3.0-FR') is not None

    def test_ignores_unknown_kwargs_from_sources_row(self) -> None:
        # bin/ingest.py passes every SOURCES field through.
        ing = _make(mode='web', journal='ascomycete-org', eissn='2100-0840',
                    skip_existing=True)
        assert ing.first == 1

    def test_source_is_the_permission_key(self) -> None:
        assert AscomyceteOrgIngestor.SOURCE == 'ascomycete-org'


class TestArticleUrl:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('number,url', [
        (1, 'https://ascomycete.org/Journal/Article/art-0001'),
        (300, URL_300),
        (12345, 'https://ascomycete.org/Journal/Article/art-12345'),
    ])
    def test_zero_padded_to_four(self, number: int, url: str) -> None:
        assert _make().article_url(number) == url

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_base_url(self) -> None:
        assert _make(base_url='https://example.org/').article_url(7) == \
            'https://example.org/Journal/Article/art-0007'


class TestParseVolumeLine:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('text,expected', [
        ('Vol. 12 (3) – 15 June 2020', ('12', '3', '2020-06-15')),
        # The current volume is published as articles appear.
        ('Vol. 18 () – 08 December 2026', ('18', None, '2026-12-08')),
        ('Vol. 1 (1) - 3 May 2010', ('1', '1', '2010-05-03')),
        ('Vol. 12 (3)', ('12', '3', None)),
        ('Something else', (None, None, None)),
    ])
    def test_variants(self, text: str,
                      expected: Tuple[Optional[str], ...]) -> None:
        assert AscomyceteOrgIngestor.parse_volume_line(text) == expected


class TestParseArticlePage:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_open_article(self) -> None:
        article = _make().parse_article_page(_soup(PAGE_300), URL_300)
        assert article is not None
        expected = {
            'title': TITLE_300,
            'author': 'Saitta S.; Carbone M.',
            'volume': '12',
            'number': '3',
            'publication_date': '2020-06-15',
            'year': '2020',
            'doi': '10.25664/art-0300',
            'access': 'open',
            'keywords': 'Pezizales, Sarcosomataceae, Donadinia',
            'pages': '67–73',
            'journal': 'Ascomycete.org',
            'eissn': '2100-0840',
            'itemtype': 'article',
            'ascomycete_id': 'art-0300',
            'url': URL_300,
            'human_url': URL_300,
            'pdf_url': URL_300,
        }
        assert {k: article.get(k) for k in expected} == expected
        assert article['abstract'].startswith(
            'Donadinia helvelloides is recorded for the first time in Italy')
        assert 'Abstract:' not in article['abstract']

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_embargoed_article(self) -> None:
        article = _make().parse_article_page(_soup(PAGE_449), URL_449)
        assert article is not None
        assert article['access'] == 'subscribers'
        assert article['volume'] == '18'
        assert 'number' not in article
        assert article['publication_date'] == '2026-12-08'
        assert article['author'] == 'Mombert A.; Moreau P.A.'
        assert 'pages' not in article

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_missing_article_is_none(self) -> None:
        assert _make().parse_article_page(
            _soup(PAGE_MISSING),
            'https://ascomycete.org/Journal/Article/art-0451') is None


class TestPdfLink:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_open_article(self) -> None:
        assert AscomyceteOrgIngestor.pdf_link(_soup(PAGE_300)) == (
            PDF_TARGET, 'AscomyceteOrg 12-03 67-73.pdf')

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_embargoed_article_has_none(self) -> None:
        # Its first link is the .bib at ctl00: never post it as the PDF.
        assert AscomyceteOrgIngestor.pdf_link(_soup(PAGE_449)) is None

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_missing_page_has_none(self) -> None:
        assert AscomyceteOrgIngestor.pdf_link(_soup(PAGE_MISSING)) is None

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_pdf_need_not_be_first(self) -> None:
        page = _attached([('t$bib', 'Citation BibTex format (.bib)'),
                          ('t$pdf', 'AscomyceteOrg 1-01 1-10.PDF')])
        assert AscomyceteOrgIngestor.pdf_link(_soup(page)) == (
            't$pdf', 'AscomyceteOrg 1-01 1-10.PDF')

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('name,pages', [
        ('AscomyceteOrg 12-03 67-73.pdf', '67–73'),
        ('AscomyceteOrg 18-01 5-5.pdf', '5'),
        ('AscomyceteOrg 9-06 401-412.PDF', '401–412'),
        ('supplementary.pdf', None),
    ])
    def test_pages_from_filename(self, name: str,
                                 pages: Optional[str]) -> None:
        assert AscomyceteOrgIngestor.pages_from_filename(name) == pages


class TestPostbackForm:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_replays_every_hidden_input(self) -> None:
        action, data = _make().postback_form(_soup(PAGE_300), PDF_TARGET)
        assert action == URL_300
        assert data == {
            '__EVENTTARGET': PDF_TARGET,
            '__EVENTARGUMENT': '',
            '__VIEWSTATE': 'vs-abc',
            '__VIEWSTATEGENERATOR': 'CA0B0334',
            '__VIEWSTATEENCRYPTED': '',
            '__EVENTVALIDATION': 'ev-xyz',
            '__RequestVerificationToken': 'tok-123',
        }


class TestDatacite:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_fetch_negotiates_datacite_json(self) -> None:
        http = FakeHttp(_site())
        assert _make(http).fetch_datacite('10.25664/art-0300') == \
            DATACITE_300
        method, url, kwargs = http.calls[-1]
        assert (method, url) == ('GET', DOI_URL_300)
        assert kwargs['headers']['Accept'] == \
            'application/vnd.datacite.datacite+json'
        assert kwargs['headers']['User-Agent'] == 'test-agent'

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('reply', [
        FakeResponse(404),
        FakeResponse(500),
        FakeResponse(200, b'<html>not json</html>'),
    ])
    def test_fetch_failure_is_none(self, reply: FakeResponse) -> None:
        http = FakeHttp(_site({DOI_URL_300: reply}))
        assert _make(http).fetch_datacite('10.25664/art-0300') is None

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_fetch_transport_error_is_none(self) -> None:
        http = FakeHttp(_site())
        http.get_error = ConnectionError('down')
        assert _make(http).fetch_datacite('10.25664/art-0300') is None

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_metadata(self) -> None:
        assert AscomyceteOrgIngestor.datacite_metadata(DATACITE_300) == {
            'author': 'Saitta, Salvatore; Carbone, Matteo',
            'title_en': 'First report of Donadinia helvelloides '
                        '(Pezizales, Sarcosomataceae) in Italy',
            'language': 'it',
            'license_raws': [
                'https://creativecommons.org/licenses/by-nc-nd/3.0/fr',
                'Creative Commons BY-NC-ND 3.0 FR',
            ],
        }

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_metadata_of_a_sparse_record(self) -> None:
        assert AscomyceteOrgIngestor.datacite_metadata(
            {'creators': [], 'titles': [{'title': 'T'}]}) == {
                'license_raws': []}


class TestLicenseVerdict:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_by_nc_nd_approved_by_the_grant(self) -> None:
        license_id, raw, approved, grant = _make().license_verdict(
            DATACITE_300)
        assert license_id == 'CC-BY-NC-ND-3.0-FR'
        assert raw == 'https://creativecommons.org/licenses/by-nc-nd/3.0/fr'
        assert approved is True
        assert grant is not None
        assert grant['id'] == 'ascomycete-org-2026-12-15'

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_rejected_without_the_grant(self) -> None:
        ing = _make(license_policy=LicensePolicy(NO_GRANT))
        assert ing.license_verdict(DATACITE_300) == (
            'CC-BY-NC-ND-3.0-FR',
            'https://creativecommons.org/licenses/by-nc-nd/3.0/fr',
            False, None)

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_an_approved_licence_needs_no_grant(self) -> None:
        record = copy.deepcopy(DATACITE_300)
        record['rightsList'] = [{
            'rights': 'Creative Commons Attribution 4.0',
            'rightsUri': 'https://creativecommons.org/licenses/by/4.0/'}]
        assert _make().license_verdict(record) == (
            'CC-BY-4.0', 'https://creativecommons.org/licenses/by/4.0/',
            True, None)

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_no_rights_is_unspecified(self) -> None:
        record = {k: v for k, v in DATACITE_300.items()
                  if k != 'rightsList'}
        assert _make().license_verdict(record) == (
            'unspecified', None, False, None)

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_another_licence_is_not_covered_by_the_grant(self) -> None:
        record = copy.deepcopy(DATACITE_300)
        record['rightsList'] = [{
            'rightsUri': 'https://creativecommons.org/licenses/by-nd/4.0/'}]
        assert _make().license_verdict(record) == (
            'CC-BY-ND-4.0', 'https://creativecommons.org/licenses/by-nd/4.0/',
            False, None)


class TestIngestArticle:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_stores_an_open_article(self) -> None:
        http = FakeHttp(_site())
        db = FakeDatabase('skol_dev')
        assert _make(http, db).ingest_article(300) == 'stored'
        doc = db[_doc_id(URL_300)]
        expected = {
            'title': TITLE_300,
            'title_en': DATACITE_300['titles'][1]['title'],
            # DataCite's full names win over the page's initials.
            'author': 'Saitta, Salvatore; Carbone, Matteo',
            'volume': '12', 'number': '3', 'pages': '67–73',
            'publication_date': '2020-06-15', 'year': '2020',
            'doi': '10.25664/art-0300', 'language': 'it',
            'journal': 'Ascomycete.org', 'eissn': '2100-0840',
            'source': 'ascomycete-org', 'itemtype': 'article',
            'url': URL_300, 'human_url': URL_300, 'pdf_url': URL_300,
            'license_id': 'CC-BY-NC-ND-3.0-FR',
            'license_raw':
                'https://creativecommons.org/licenses/by-nc-nd/3.0/fr',
        }
        assert {k: doc.get(k) for k in expected} == expected
        grant = doc['license_permission']
        assert grant['id'] == 'ascomycete-org-2026-12-15'
        assert grant['granted_by'].startswith('Nicolas Van Vooren')
        assert grant['date'] == '2026-12-15'
        assert grant['evidence'].startswith('docs/permissions/')
        assert 'license_raws' not in doc
        assert 'created_at' in doc
        assert db.get_attachment(doc['_id'], 'article.pdf') == PDF_BYTES

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_posts_the_pdf_postback_as_a_form(self) -> None:
        http = FakeHttp(_site())
        _make(http).ingest_article(300)
        posts = [(url, kw) for m, url, kw in http.calls if m == 'POST']
        assert len(posts) == 1
        url, kwargs = posts[0]
        assert url == URL_300
        assert kwargs['data']['__EVENTTARGET'] == PDF_TARGET
        assert kwargs['data']['__VIEWSTATE'] == 'vs-abc'
        assert 'json' not in kwargs
        assert kwargs['headers']['User-Agent'] == 'test-agent'

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_missing_article(self) -> None:
        url = 'https://ascomycete.org/Journal/Article/art-0451'
        http = FakeHttp({url: _html(PAGE_MISSING)})
        db = FakeDatabase('skol_dev')
        ing = _make(http, db)
        assert ing.ingest_article(451) == 'missing'
        assert http.urls('GET') == [url]
        assert len(db) == 0
        assert ing.failures == []

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_embargoed_article_is_left_for_later(self) -> None:
        http = FakeHttp(_site())
        db = FakeDatabase('skol_dev')
        ing = _make(http, db)
        assert ing.ingest_article(449) == 'embargoed'
        assert http.urls('GET') == [URL_449]  # no DataCite, no POST
        assert len(db) == 0
        assert ing.failures == []

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_rejected_licence_downloads_nothing(self) -> None:
        http = FakeHttp(_site())
        db = FakeDatabase('skol_dev')
        ing = _make(http, db, license_policy=LicensePolicy(NO_GRANT))
        assert ing.ingest_article(300) == 'rejected'
        assert http.urls('POST') == []
        assert len(db) == 0
        assert ing.failures == []

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_datacite_failure_is_retried_later(self) -> None:
        http = FakeHttp(_site({DOI_URL_300: FakeResponse(503)}))
        db = FakeDatabase('skol_dev')
        ing = _make(http, db)
        assert ing.ingest_article(300) == 'failed'
        assert http.urls('POST') == []
        assert len(db) == 0
        assert len(ing.failures) == 1
        assert 'art-0300' in ing.failures[0]

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('reply', [
        FakeResponse(200, b'<!DOCTYPE html><html>Error</html>',
                     {'Content-Type': 'text/html'}),
        FakeResponse(500),
        FakeResponse(200, b''),
    ])
    def test_postback_that_is_not_a_pdf_fails(
            self, reply: FakeResponse) -> None:
        http = FakeHttp(_site(), post_reply=reply)
        db = FakeDatabase('skol_dev')
        ing = _make(http, db)
        assert ing.ingest_article(300) == 'failed'
        assert len(db) == 0
        assert len(ing.failures) == 1

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_page_fetch_failure(self) -> None:
        http = FakeHttp({URL_300: FakeResponse(500)})
        ing = _make(http)
        assert ing.ingest_article(300) == 'failed'
        assert len(ing.failures) == 1

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_already_stored_is_skipped_without_a_request(self) -> None:
        db = FakeDatabase('skol_dev')
        doc: Dict[str, Any] = {'_id': _doc_id(URL_300), 'pdf_url': URL_300}
        db.save(doc)
        db.put_attachment(doc, io.BytesIO(PDF_BYTES),
                          'article.pdf', 'application/pdf')
        http = FakeHttp(_site())
        assert _make(http, db).ingest_article(300) == 'skipped'
        assert http.calls == []

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_robots_denial(self) -> None:
        robots = MagicMock()
        robots.can_fetch.return_value = False
        http = FakeHttp(_site())
        ing = _make(http, robot_parser=robots)
        assert ing.ingest_article(300) == 'blocked'
        assert http.calls == []

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_dry_run_reads_the_licence_but_downloads_nothing(self) -> None:
        http = FakeHttp(_site())
        db = FakeDatabase('skol_dev')
        assert _make(http, db, dry_run=True).ingest_article(300) == 'dry-run'
        assert http.urls('GET') == [URL_300, DOI_URL_300]
        assert http.urls('POST') == []
        assert len(db) == 0


class TestIngestWalk:
    @staticmethod
    def _run(outcomes: Dict[int, str],
             **kwargs: Any) -> Tuple[AscomyceteOrgIngestor, List[int]]:
        ing = _make(**kwargs)
        tried: List[int] = []

        def fake(number: int) -> str:
            tried.append(number)
            return outcomes.get(number, 'missing')

        ing.ingest_article = fake  # type: ignore[method-assign]
        ing.ingest()
        return ing, tried

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_stops_after_a_run_of_missing(self) -> None:
        _, tried = self._run({1: 'stored', 2: 'embargoed', 4: 'stored'},
                             max_missing=3)
        # 3 is a gap; 5, 6, 7 are the run that stops the walk.
        assert tried == [1, 2, 3, 4, 5, 6, 7]

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_failures_count_toward_the_run(self) -> None:
        # A site that is down stops the walk instead of looping on.
        _, tried = self._run({1: 'stored', 2: 'failed', 3: 'failed',
                              4: 'failed', 5: 'stored'}, max_missing=3)
        assert tried == [1, 2, 3, 4]

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('outcome', [
        'skipped', 'embargoed', 'rejected', 'blocked', 'dry-run'])
    def test_other_outcomes_end_a_run(self, outcome: str) -> None:
        _, tried = self._run({1: 'missing', 2: 'missing', 3: outcome,
                              4: 'missing', 5: 'missing'}, max_missing=3)
        assert tried == [1, 2, 3, 4, 5, 6]

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_starts_at_first(self) -> None:
        _, tried = self._run({440: 'stored'}, first=440, max_missing=2)
        assert tried == [440, 441, 442]

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    @pytest.mark.parametrize('outcome', ['stored', 'dry-run'])
    def test_limit_counts_stored_articles(self, outcome: str) -> None:
        _, tried = self._run({1: outcome, 2: 'embargoed', 3: outcome,
                              4: outcome}, limit=2, max_missing=5)
        assert tried == [1, 2, 3]

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_counts_outcomes(self) -> None:
        ing, _ = self._run({1: 'stored', 2: 'embargoed', 3: 'stored'},
                           max_missing=2)
        assert ing.counts == {'stored': 2, 'embargoed': 1, 'missing': 2}


class TestRegistry:
    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_sources_row(self) -> None:
        row = PublicationRegistry.SOURCES['ascomycete-org']
        assert row['ingestor_class'] == 'AscomyceteOrgIngestor'
        assert row['source'] == 'ascomycete-org'
        assert row['journal'] == 'ascomycete-org'
        assert row['eissn'] == '2100-0840'
        assert not row.get('static')

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_journal_row(self) -> None:
        journal = PublicationRegistry.JOURNALS['ascomycete-org']
        assert journal['name'] == 'Ascomycete.org'
        assert journal['eissn'] == '2100-0840'

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_robots(self) -> None:
        assert PublicationRegistry.get_robots_url('ascomycete-org') == \
            'https://ascomycete.org/robots.txt'

    @pytest.mark.xfail(strict=True, reason=NOT_YET)
    def test_bin_ingest_knows_the_class(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                               / 'bin'))
        import ingest  # type: ignore[import-not-found]
        assert ingest.INGESTOR_CLASSES['AscomyceteOrgIngestor'] \
            is AscomyceteOrgIngestor
