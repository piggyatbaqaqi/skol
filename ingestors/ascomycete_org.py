"""
AscomyceteOrgIngestor for the journal Ascomycete.org (Trello 703uNmmA).

https://ascomycete.org/Journal is open access after a one-year embargo
(eISSN 2100-0840, DOI prefix 10.25664 at DataCite).  Its licence, CC
BY-NC-ND 3.0 FR, is not approved on its own; the publisher's grant of
2026-12-15 (``permissions`` in ``data/approved_licenses.json``) lets
this source ingest it.  Each document records both the published
licence and the grant.

Navigation (the year archives and list paging are ASP.NET postbacks,
so they are skipped):

1. Walk ``/Journal/Article/art-NNNN`` from ``first`` upward.  A number
   with no article answers HTTP 200 with an empty page; stop after
   ``max_missing`` such numbers in a row.
2. Read the article's metadata from the page (DNN module 526).
   Articles still under embargo ("Only for subscribers") offer no PDF
   and are left for a later run.
3. Read the licence from the DataCite record (``rightsList``), fetched
   from doi.org by content negotiation, with the full author names.
4. Download the PDF by replaying the page's postback for its
   "Attached Files" ``.pdf`` link: POST every hidden input of the form
   with ``__EVENTTARGET`` set to that link.
5. Store the document and attach the PDF as ``article.pdf``.
"""

import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin
from uuid import NAMESPACE_URL, uuid5

from bs4 import BeautifulSoup, Tag

from .download_kind import PDF, download_kind
from .ingestor import Ingestor
from .licenses import LicensePolicy
from .timestamps import set_timestamps

# (license_id, raw statement, approved, permission grant or None)
LicenseVerdict = Tuple[Optional[str], Optional[str], bool,
                       Optional[Dict[str, Any]]]

# Outcomes that count toward the run of missing numbers ending a walk.
_RUN_OUTCOMES = frozenset({'missing', 'failed'})
# Outcomes that count toward ``limit``.
_LIMIT_OUTCOMES = frozenset({'stored', 'dry-run'})

_MONTHS = {name: i for i, names in enumerate([
    ('january', 'janvier'), ('february', 'février', 'fevrier'),
    ('march', 'mars'), ('april', 'avril'), ('may', 'mai'),
    ('june', 'juin'), ('july', 'juillet'), ('august', 'août', 'aout'),
    ('september', 'septembre'), ('october', 'octobre'),
    ('november', 'novembre'), ('december', 'décembre', 'decembre'),
], start=1) for name in names}

# "Vol. 12 (3) – 15 June 2020"; the issue may be empty, the date absent.
_VOLUME_LINE = re.compile(
    r'^Vol\.\s*(\d+)\s*(?:\(\s*([^)]*?)\s*\))?'
    r'(?:\s*[–—-]\s*(\d{1,2})\s+(\w+)\s+(\d{4}))?', re.UNICODE)
# href="javascript:__doPostBack('<target>','')"
_POSTBACK = re.compile(r"__doPostBack\('([^']+)'")
# "AscomyceteOrg 12-03 67-73.pdf"
_PDF_NAME = re.compile(r'^AscomyceteOrg\s+\S+\s+(\d+)-(\d+)\.pdf$', re.I)


def _text(node: Any) -> str:
    """The node's text with whitespace collapsed."""
    return ' '.join(node.get_text(' ').split())


class AscomyceteOrgIngestor(Ingestor):
    """Ingestor for Ascomycete.org articles."""

    SUPPORTS_DRY_RUN = True

    SOURCE = 'ascomycete-org'
    BASE_URL = 'https://ascomycete.org'
    JOURNAL = 'Ascomycete.org'
    EISSN = '2100-0840'
    DOI_RESOLVER = 'https://doi.org'
    DATACITE_ACCEPT = 'application/vnd.datacite.datacite+json'

    first: int
    max_missing: int
    base_url: str
    limit: Optional[int]
    dry_run: bool
    license_policy: LicensePolicy
    counts: Dict[str, int]

    def __init__(
        self,
        first: int = 1,
        max_missing: int = 10,
        base_url: Optional[str] = None,
        limit: Optional[int] = None,
        dry_run: bool = False,
        license_policy: Optional[LicensePolicy] = None,
        **kwargs: Any
    ) -> None:
        """
        Initialize the AscomyceteOrgIngestor.

        Args:
            first: The first article number to try.
            max_missing: Stop after this many article numbers in a row
                that have no article (or could not be fetched).
            base_url: Site root (default: BASE_URL).
            limit: Stop after this many articles stored (or, in a dry
                run, that would have been).
            dry_run: Read pages and licences, but download no PDF and
                write nothing to CouchDB.
            license_policy: Approved-licence policy; default the shipped
                ``approved_licenses.json``.
            **kwargs: Base class arguments (db, user_agent, robot_parser...)
        """
        super().__init__(**kwargs)
        self.first = int(first)
        self.max_missing = int(max_missing)
        self.base_url = (base_url or self.BASE_URL).rstrip('/')
        self.limit = limit
        self.dry_run = dry_run
        self.license_policy = (license_policy if license_policy is not None
                               else LicensePolicy.default())
        self.counts = {}

    def article_url(self, number: int) -> str:
        """The page of article ``number`` (``.../art-0300``)."""
        return f"{self.base_url}/Journal/Article/art-{number:04d}"

    def ingest(self) -> None:
        """
        Walk the article numbers from ``first``; stop after
        ``max_missing`` in a row are missing or failed, or at ``limit``.
        Tallies each outcome of ingest_article in ``counts``.
        """
        run = 0
        counted = 0
        number = self.first
        while True:
            outcome = self.ingest_article(number)
            self.counts[outcome] = self.counts.get(outcome, 0) + 1
            run = run + 1 if outcome in _RUN_OUTCOMES else 0
            if outcome in _LIMIT_OUTCOMES:
                counted += 1
            if self.limit is not None and counted >= self.limit:
                if self.verbosity >= 2:
                    print(f"Reached limit of {self.limit}")
                break
            if run >= self.max_missing:
                break
            number += 1
        if self.verbosity >= 2:
            tally = ', '.join(f"{k} {v}" for k, v in sorted(
                self.counts.items()))
            print(f"Ascomycete.org: art-{self.first:04d}..art-{number:04d}: "
                  f"{tally}")

    def ingest_article(self, number: int) -> str:
        """
        Ingest one article.

        Returns:
            The outcome: ``'stored'``, ``'skipped'`` (already has its
            PDF), ``'missing'`` (no such article), ``'embargoed'``,
            ``'rejected'`` (licence not approved and no grant),
            ``'blocked'`` (robots.txt), ``'dry-run'`` or ``'failed'``
            (recorded with record_failure; a rerun retries it).
        """
        url = self.article_url(number)
        label = f"art-{number:04d}"

        def fail(message: str) -> str:
            if self.verbosity >= 1:
                print(f"{label}: {message} (failure)")
            self.record_failure(f"{label}: {message}")
            return 'failed'

        def note(outcome: str, message: str, level: int = 2) -> str:
            if self.verbosity >= level:
                print(f"{label}: {message}")
            return outcome

        if self._is_url_ingested(url):
            return note('skipped', 'already has its PDF', 3)
        if not self.robot_parser.can_fetch(self.user_agent, url):
            return note('blocked', f"robots.txt forbids {url}", 1)
        try:
            response = self.http_client.get(
                url, headers={'User-Agent': self.user_agent})
        except Exception as e:
            return fail(f"page fetch failed ({type(e).__name__})")
        if response.status_code != 200:
            return fail(f"page fetch failed (HTTP {response.status_code})")
        soup = BeautifulSoup(response.content, 'html.parser')
        article = self.parse_article_page(soup, url)
        if article is None:
            return note('missing', 'no article', 3)
        if article.get('access') != 'open':
            return note('embargoed', 'under embargo')
        link = self.pdf_link(soup)
        if link is None:
            return fail('open access but no PDF link')
        doi = article.get('doi')
        if not doi:
            return fail('no DOI on the page')
        record = self.fetch_datacite(doi)
        if record is None:
            return fail(f"no DataCite record for {doi}")
        license_id, raw, approved, grant = self.license_verdict(record)
        if not approved:
            return note('rejected',
                        f"licence {license_id or raw!r} not approved", 1)
        if self.dry_run:
            how = f" by grant {grant['id']}" if grant else ''
            return note('dry-run', f"[dry run] {license_id}{how}: "
                        f"{article.get('title', '')[:60]}")

        action, data = self.postback_form(soup, link[0])
        try:
            reply = self.http_client.post(
                action, data=data,
                headers={'User-Agent': self.user_agent, 'Referer': url})
        except Exception as e:
            return fail(f"PDF download failed ({type(e).__name__})")
        if reply.status_code != 200:
            return fail(f"PDF download failed (HTTP {reply.status_code})")
        pdf_bytes: bytes = reply.content
        if download_kind(pdf_bytes) != PDF:
            return fail('PDF download is not a PDF')

        doc = self.article_doc(article, record, license_id, raw, grant)
        self._store(doc, pdf_bytes)
        return note('stored', f"stored {doc.get('title', '')[:60]}")

    def article_doc(
        self,
        article: Dict[str, Any],
        record: Dict[str, Any],
        license_id: Optional[str],
        raw: Optional[str],
        grant: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """The CouchDB document for one article (no _id or timestamps)."""
        doc = {k: v for k, v in article.items() if k != 'access'}
        extra = self.datacite_metadata(record)
        extra.pop('license_raws', None)
        doc.update(extra)
        doc['source'] = self.SOURCE
        doc['meta'] = {'source': self.SOURCE,
                       'url': f"{self.base_url}/Journal"}
        doc['license_id'] = license_id
        doc['license_raw'] = raw
        if grant is not None:
            doc['license_permission'] = grant
        return doc

    def _store(self, doc: Dict[str, Any], pdf_bytes: bytes) -> None:
        """Save ``doc`` (keeping an existing record's _rev) and attach
        ``pdf_bytes`` as article.pdf."""
        doc['_id'] = uuid5(NAMESPACE_URL, doc['url']).hex
        existing = self.db.get(doc['_id'])
        if existing is not None:
            doc['_rev'] = existing['_rev']
            if existing.get('create_time'):
                doc['create_time'] = existing['create_time']
            set_timestamps(doc)
        else:
            set_timestamps(doc, is_new=True)
        self.db.save(doc)
        self.db.put_attachment(doc, BytesIO(pdf_bytes), 'article.pdf',
                               'application/pdf')

    def parse_article_page(
        self, soup: BeautifulSoup, url: str
    ) -> Optional[Dict[str, Any]]:
        """
        The article's metadata from its page, or None when the page
        holds no article.

        Keys: title, author, volume, number, publication_date, year,
        doi, abstract, keywords, access (``'open'`` or
        ``'subscribers'``), pages (from the PDF's file name), journal,
        eissn, itemtype, ascomycete_id, url, human_url, pdf_url.
        """
        title_tag = soup.find(id='dnn_ctr526_dnnTITLE_titleLabel')
        title = _text(title_tag) if title_tag is not None else ''
        if not title:
            return None
        module = soup.find('div', class_='DnnModule-526')
        scope: Any = module if isinstance(module, Tag) else soup
        article: Dict[str, Any] = {
            'title': title,
            'journal': self.JOURNAL,
            'eissn': self.EISSN,
            'itemtype': 'article',
            'url': url,
            'human_url': url,
            'pdf_url': url,
        }
        id_match = re.search(r'art-\d+', url)
        if id_match:
            article['ascomycete_id'] = id_match.group(0)
        for span in scope.find_all('span', class_='SubHead'):
            strong = span.find('strong')
            if strong is not None:
                names = [n.strip() for n in _text(strong).split(', ')]
                article['author'] = '; '.join(n for n in names if n)
                break
        for para in scope.find_all('p'):
            text = _text(para)
            if text.startswith('Vol.'):
                volume, number, date = self.parse_volume_line(text)
                article.update({k: v for k, v in (
                    ('volume', volume), ('number', number),
                    ('publication_date', date)) if v})
                if date:
                    article['year'] = date[:4]
            elif text.lower().startswith('doi:'):
                article['doi'] = text[4:].strip()
            elif text.startswith('Abstract:') and 'abstract' not in article:
                article['abstract'] = text[len('Abstract:'):].strip()
        article['access'] = (
            'open' if scope.find(class_='fa-unlock') is not None
            else 'subscribers')
        keywords = soup.find('meta', attrs={'name': 'keywords'})
        if isinstance(keywords, Tag):
            content = ' '.join(str(keywords.get('content') or '').split())
            if content:
                article['keywords'] = content
        link = self.pdf_link(soup)
        if link is not None:
            pages = self.pages_from_filename(link[1])
            if pages:
                article['pages'] = pages
        return article

    @staticmethod
    def parse_volume_line(
        text: str
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """``'Vol. 12 (3) – 15 June 2020'`` to (volume, number, ISO
        date); parts that are absent or unreadable are None."""
        match = _VOLUME_LINE.match(text.strip())
        if not match:
            return None, None, None
        volume, number, day, month, year = match.groups()
        date = None
        month_no = _MONTHS.get((month or '').lower())
        if day and month_no and year:
            date = f"{year}-{month_no:02d}-{int(day):02d}"
        return volume, number or None, date

    @staticmethod
    def pdf_link(soup: BeautifulSoup) -> Optional[Tuple[str, str]]:
        """(postback event target, file name) of the first "Attached
        Files" link whose text ends in ``.pdf``; None if there is none."""
        for anchor in soup.find_all('a', href=True):
            target = _POSTBACK.search(str(anchor['href']))
            name = _text(anchor)
            if target and name.lower().endswith('.pdf'):
                return target.group(1), name
        return None

    @staticmethod
    def pages_from_filename(name: str) -> Optional[str]:
        """``'AscomyceteOrg 12-03 67-73.pdf'`` to ``'67–73'``."""
        match = _PDF_NAME.match(name.strip())
        if not match:
            return None
        first, last = match.groups()
        return first if first == last else f"{first}–{last}"

    def postback_form(
        self, soup: BeautifulSoup, event_target: str
    ) -> Tuple[str, Dict[str, str]]:
        """(absolute form action, form data) that replays the postback
        for ``event_target``: every hidden input, with __EVENTTARGET
        set and __EVENTARGUMENT empty."""
        form = soup.find('form')
        action = ''
        scope: Any = soup
        if isinstance(form, Tag):
            action = str(form.get('action') or '')
            scope = form
        data: Dict[str, str] = {}
        for field in scope.find_all('input'):
            if str(field.get('type') or '').lower() != 'hidden':
                continue
            name = field.get('name')
            if name:
                data[str(name)] = str(field.get('value') or '')
        data['__EVENTTARGET'] = event_target
        data['__EVENTARGUMENT'] = ''
        return urljoin(self.base_url + '/', action), data

    def fetch_datacite(self, doi: str) -> Optional[Dict[str, Any]]:
        """The DataCite JSON record for ``doi``, or None on a transport
        error, a status other than 200, or a reply that is not JSON."""
        url = f"{self.DOI_RESOLVER}/{doi}"
        try:
            response = self.http_client.get(
                url, headers={'Accept': self.DATACITE_ACCEPT,
                              'User-Agent': self.user_agent})
        except Exception as e:
            if self.verbosity >= 1:
                print(f"  DataCite fetch failed: {url} ({type(e).__name__})")
            return None
        if response.status_code != 200:
            if self.verbosity >= 1:
                print(f"  DataCite fetch failed: {url} "
                      f"(HTTP {response.status_code})")
            return None
        try:
            record = response.json()
        except ValueError:
            if self.verbosity >= 1:
                print(f"  DataCite reply was not JSON: {url}")
            return None
        return record if isinstance(record, dict) else None

    @staticmethod
    def datacite_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
        """author (full names), title_en (an English translated title),
        language and license_raws (each rightsUri, then each rights
        string) from a DataCite record; absent fields are left out."""
        out: Dict[str, Any] = {}
        names = [str(c.get('name') or '').strip()
                 for c in record.get('creators') or []
                 if isinstance(c, dict)]
        if any(names):
            out['author'] = '; '.join(n for n in names if n)
        for title in record.get('titles') or []:
            if (isinstance(title, dict)
                    and title.get('titleType') == 'TranslatedTitle'
                    and str(title.get('lang') or '').lower().startswith('en')
                    and title.get('title')):
                out['title_en'] = ' '.join(str(title['title']).split())
                break
        if record.get('language'):
            out['language'] = record['language']
        rights = [r for r in record.get('rightsList') or []
                  if isinstance(r, dict)]
        raws: List[str] = [str(r['rightsUri']) for r in rights
                           if r.get('rightsUri')]
        raws += [str(r['rights']) for r in rights if r.get('rights')]
        out['license_raws'] = raws
        return out

    def license_verdict(self, record: Dict[str, Any]) -> LicenseVerdict:
        """
        The licence of a DataCite record, and the grant that approves
        it for this source when the licence alone is not approved.

        Returns:
            (license_id, raw, approved, permission).  ``approved`` is
            True when either the licence or a grant approves it.
        """
        raws = self.datacite_metadata(record)['license_raws']
        year_text = str(record.get('publicationYear') or '')
        license_id, raw, approved = self.license_policy.evaluate(
            raws, year=int(year_text) if year_text.isdigit() else None)
        if approved:
            return license_id, raw, True, None
        grant = self.license_policy.permission(self.SOURCE, license_id)
        return license_id, raw, grant is not None, grant
