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

from typing import Any, Dict, Optional, Tuple

from bs4 import BeautifulSoup

from .ingestor import Ingestor
from .licenses import LicensePolicy

# (license_id, raw statement, approved, permission grant or None)
LicenseVerdict = Tuple[Optional[str], Optional[str], bool,
                       Optional[Dict[str, Any]]]


class AscomyceteOrgIngestor(Ingestor):
    """Ingestor for Ascomycete.org articles."""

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
        raise NotImplementedError('ascomycete.org ingestor')

    def ingest(self) -> None:
        """
        Walk the article numbers from ``first``; stop after
        ``max_missing`` in a row are missing or failed, or at ``limit``.
        Tallies each outcome of ingest_article in ``counts``.
        """
        raise NotImplementedError('ascomycete.org ingestor')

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
        raise NotImplementedError('ascomycete.org ingestor')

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
        raise NotImplementedError('ascomycete.org ingestor')

    @staticmethod
    def parse_volume_line(
        text: str
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """``'Vol. 12 (3) – 15 June 2020'`` to (volume, number, ISO
        date); parts that are absent or unreadable are None."""
        raise NotImplementedError('ascomycete.org ingestor')

    @staticmethod
    def pdf_link(soup: BeautifulSoup) -> Optional[Tuple[str, str]]:
        """(postback event target, file name) of the first "Attached
        Files" link whose text ends in ``.pdf``; None if there is none."""
        raise NotImplementedError('ascomycete.org ingestor')

    @staticmethod
    def pages_from_filename(name: str) -> Optional[str]:
        """``'AscomyceteOrg 12-03 67-73.pdf'`` to ``'67–73'``."""
        raise NotImplementedError('ascomycete.org ingestor')

    def postback_form(
        self, soup: BeautifulSoup, event_target: str
    ) -> Tuple[str, Dict[str, str]]:
        """(absolute form action, form data) that replays the postback
        for ``event_target``: every hidden input, with __EVENTTARGET
        set and __EVENTARGUMENT empty."""
        raise NotImplementedError('ascomycete.org ingestor')

    def fetch_datacite(self, doi: str) -> Optional[Dict[str, Any]]:
        """The DataCite JSON record for ``doi``, or None on a transport
        error, a status other than 200, or a reply that is not JSON."""
        raise NotImplementedError('ascomycete.org ingestor')

    @staticmethod
    def datacite_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
        """author (full names), title_en (an English translated title),
        language and license_raws (each rightsUri, then each rights
        string) from a DataCite record; absent fields are left out."""
        raise NotImplementedError('ascomycete.org ingestor')

    def license_verdict(self, record: Dict[str, Any]) -> LicenseVerdict:
        """
        The licence of a DataCite record, and the grant that approves
        it for this source when the licence alone is not approved.

        Returns:
            (license_id, raw, approved, permission).  ``approved`` is
            True when either the licence or a grant approves it.
        """
        raise NotImplementedError('ascomycete.org ingestor')
