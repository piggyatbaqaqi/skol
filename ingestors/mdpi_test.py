"""Tests for ingestors/mdpi.py.

No network: ``_fetch_page`` is replaced by a fake that serves fixture
HTML and records every URL asked for.

Trello #504: ``_extract_volume_issue_links`` deduplicated volume links
by comparing each link's raw ``href`` (often relative,
``/journal/jof/volume/11``) with the absolute URLs it had stored, so a
volume linked twice from the index page was fetched twice.  Those tests
are marked xfail until the fix; the rest pin down today's behaviour.

Run with: python -m pytest ingestors/mdpi_test.py -v
"""

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
from bs4 import BeautifulSoup

from .mdpi import MdpiIngestor

BASE = 'https://www.mdpi.com'
INDEX = f'{BASE}/journal/jof'
VOL11 = f'{BASE}/journal/jof/volume/11'
VOL10 = f'{BASE}/journal/jof/volume/10'

ISSUE_ARTICLES = """
<div class="article-list">
  <div class="article-item">
    <span class="label">Open Access</span>
    <a class="title-link" href="/2309-608X/11/1/42">A new Inocybe from Iceland</a>
    <div class="authors">Ann Smith and Bob Jones</div>
    <a href="https://doi.org/10.3390/jof11010042">doi</a>
    <div class="abstract"><b>Abstract:</b> Inocybe borealis is described.</div>
    <div>(This article belongs to Section Fungal Taxonomy)</div>
  </div>
  <div class="article-item">
    <span class="label">Subscription</span>
    <a class="title-link" href="/2309-608X/11/1/43">A closed article</a>
  </div>
</div>
"""


def make_ingestor(**kwargs: Any) -> MdpiIngestor:
    robot_parser = MagicMock()
    robot_parser.can_fetch.return_value = True
    return MdpiIngestor(db=MagicMock(), user_agent='test-agent',
                        robot_parser=robot_parser, verbosity=0, **kwargs)


class FakeWeb:
    """Serves ``pages`` (absolute URL -> HTML); None for any other URL."""

    def __init__(self, pages: Dict[str, str]) -> None:
        self.pages = pages
        self.fetched: List[str] = []

    def __call__(self, url: str) -> Optional[BeautifulSoup]:
        self.fetched.append(url)
        html = self.pages.get(url)
        return BeautifulSoup(html, 'html.parser') if html else None


def links(*hrefs: str) -> str:
    return ''.join(f'<a href="{h}">link</a>' for h in hrefs)


def soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, 'html.parser')


def serve(monkeypatch: pytest.MonkeyPatch, ingestor: MdpiIngestor,
          pages: Dict[str, str]) -> FakeWeb:
    web = FakeWeb(pages)
    monkeypatch.setattr(ingestor, '_fetch_page', web)
    return web


# --- Trello #504: volume-link dedup ------------------------------------

@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='Trello #504: dedup compares href to full URL')
def test_a_volume_linked_twice_is_fetched_once(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The sidebar and the page body both link volume 11."""
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {VOL11: links('/2309-608X/11/1')})
    index = soup(links('/journal/jof/volume/11', '/journal/jof/volume/11'))
    issues = ing._extract_volume_issue_links(index)
    assert web.fetched == [VOL11]
    assert [i['url'] for i in issues] == [f'{BASE}/2309-608X/11/1']


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='Trello #504: dedup compares href to full URL')
def test_absolute_then_relative_link_is_one_volume(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {VOL11: links('/2309-608X/11/1')})
    index = soup(links(VOL11, '/journal/jof/volume/11'))
    ing._extract_volume_issue_links(index)
    assert web.fetched == [VOL11]


# --- _extract_volume_issue_links: today's behaviour --------------------

def test_relative_then_absolute_link_is_one_volume(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Already right: the absolute href equals the stored full URL."""
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {VOL11: links('/2309-608X/11/1')})
    ing._extract_volume_issue_links(
        soup(links('/journal/jof/volume/11', VOL11)))
    assert web.fetched == [VOL11]


def test_issues_of_each_volume_in_page_order(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {
        VOL11: links('/2309-608X/11/1', '/2309-608X/11/2'),
        VOL10: links('/2309-608X/10/12')})
    issues = ing._extract_volume_issue_links(soup(links(
        '/journal/jof/volume/11', '/journal/jof/volume/10',
        '/about')))
    assert web.fetched == [VOL11, VOL10]
    assert issues == [
        {'url': f'{BASE}/2309-608X/11/1', 'volume': '11', 'issue': '1'},
        {'url': f'{BASE}/2309-608X/11/2', 'volume': '11', 'issue': '2'},
        {'url': f'{BASE}/2309-608X/10/12', 'volume': '10', 'issue': '12'},
    ]


def test_an_issue_linked_twice_appears_once(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    serve(monkeypatch, ing, {VOL11: links(
        '/2309-608X/11/1', f'{BASE}/2309-608X/11/1')})
    issues = ing._extract_volume_issue_links(
        soup(links('/journal/jof/volume/11')))
    assert [i['url'] for i in issues] == [f'{BASE}/2309-608X/11/1']


def test_a_volume_page_that_fails_is_skipped(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {VOL10: links('/2309-608X/10/1')})
    issues = ing._extract_volume_issue_links(soup(links(
        '/journal/jof/volume/11', '/journal/jof/volume/10')))
    assert web.fetched == [VOL11, VOL10]
    assert [i['volume'] for i in issues] == ['10']


def test_no_volume_links_no_fetches(monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {})
    assert ing._extract_volume_issue_links(soup(links('/about'))) == []
    assert web.fetched == []


# --- URL formatting ----------------------------------------------------

@pytest.mark.parametrize('url', [f'{BASE}/2309-608X/11/1/42',
                                 f'{BASE}/2309-608X/11/1/42/'])
def test_format_pdf_url(url: str) -> None:
    assert make_ingestor().format_pdf_url({'url': url}) == (
        f'{BASE}/2309-608X/11/1/42/pdf')


def test_format_human_url() -> None:
    url = f'{BASE}/2309-608X/11/1/42'
    assert make_ingestor().format_human_url({'url': url}) == url


# --- ingest() dispatch -------------------------------------------------

def test_ingest_prefers_the_index(monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor(index_url=INDEX, rss_url=f'{BASE}/rss/journal/jof')
    index, rss = MagicMock(), MagicMock()
    monkeypatch.setattr(ing, 'ingest_from_index', index)
    monkeypatch.setattr(ing, 'ingest_from_rss', rss)
    ing.ingest()
    index.assert_called_once_with(INDEX)
    rss.assert_not_called()


def test_ingest_from_rss(monkeypatch: pytest.MonkeyPatch) -> None:
    feed = f'{BASE}/rss/journal/jof'
    ing = make_ingestor(rss_url=feed)
    rss = MagicMock()
    monkeypatch.setattr(ing, 'ingest_from_rss', rss)
    ing.ingest()
    rss.assert_called_once_with(feed)


def test_ingest_needs_a_source() -> None:
    with pytest.raises(ValueError):
        make_ingestor().ingest()


def test_constructor_keeps_its_arguments() -> None:
    ing = make_ingestor(journal_code='jof', issn='2309-608X')
    assert (ing.journal_code, ing.issn, ing.index_url, ing.rss_url) == (
        'jof', '2309-608X', None, None)


# --- _extract_articles_from_issue --------------------------------------

def test_only_open_access_articles_with_their_metadata() -> None:
    articles = make_ingestor()._extract_articles_from_issue(
        soup(ISSUE_ARTICLES), '11', '1')
    assert articles == [{
        'url': f'{BASE}/2309-608X/11/1/42',
        'title': 'A new Inocybe from Iceland',
        'volume': '11',
        'number': '1',
        'itemtype': 'article',
        'authors': 'Ann Smith and Bob Jones',
        'doi': '10.3390/jof11010042',
        'abstract': 'Inocybe borealis is described.',
        'section': 'Fungal Taxonomy',
    }]


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason='"by " is stripped only in the text fallback')
def test_a_leading_by_is_stripped_from_an_authors_element() -> None:
    """The operator's choice (2026-12-04): strip "by " whichever way
    the authors were found."""
    html = ISSUE_ARTICLES.replace('>Ann Smith and Bob Jones<',
                                  '>by Ann Smith and Bob Jones<')
    articles = make_ingestor()._extract_articles_from_issue(
        soup(html), '11', '1')
    assert articles[0]['authors'] == 'Ann Smith and Bob Jones'


def test_a_leading_by_is_stripped_in_the_text_fallback() -> None:
    html = ('<div><span>Open Access</span>'
            '<a href="/2309-608X/11/1/42">A title</a>\n'
            '<span>by Ann Smith, Cy Ode and Bob Jones</span>\n</div>')
    articles = make_ingestor()._extract_articles_from_issue(
        soup(html), '11', '1')
    assert articles[0]['authors'] == 'Ann Smith, Cy Ode and Bob Jones'


def test_an_open_access_item_without_an_article_link_is_skipped() -> None:
    html = '<div><span>Open Access</span><a href="/about">x</a></div>'
    assert make_ingestor()._extract_articles_from_issue(
        soup(html), '11', '1') == []


# --- ingest_from_index -------------------------------------------------

ISSUE1 = f'{BASE}/2309-608X/11/1'
ISSUE2 = f'{BASE}/2309-608X/11/2'


def site() -> Dict[str, str]:
    return {INDEX: links('/journal/jof/volume/11'),
            VOL11: links('/2309-608X/11/1', '/2309-608X/11/2'),
            ISSUE1: ISSUE_ARTICLES,
            ISSUE2: '<div>No open access here</div>'}


def test_ingest_from_index_ingests_each_issue(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    serve(monkeypatch, ing, site())
    store = MagicMock()
    monkeypatch.setattr(ing, '_ingest_documents', store)
    ing.ingest_from_index(INDEX)
    store.assert_called_once()
    kwargs = store.call_args.kwargs
    assert [d['url'] for d in kwargs['documents']] == [
        f'{BASE}/2309-608X/11/1/42']
    assert kwargs['meta'] == {'source': 'mdpi', 'volume': '11',
                              'issue': '1'}
    assert kwargs['bibtex_link'] == ISSUE1


def test_ingest_from_index_max_issues(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    web = serve(monkeypatch, ing, site())
    monkeypatch.setattr(ing, '_ingest_documents', MagicMock())
    ing.ingest_from_index(INDEX, max_issues=1)
    assert ISSUE2 not in web.fetched


def test_ingest_from_index_when_the_index_fails(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ing = make_ingestor()
    web = serve(monkeypatch, ing, {})
    store = MagicMock()
    monkeypatch.setattr(ing, '_ingest_documents', store)
    ing.ingest_from_index(INDEX)
    assert web.fetched == [INDEX]
    store.assert_not_called()
