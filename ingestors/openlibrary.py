"""
OpenLibraryIngestor: one author's scanned books, found through Open
Library and downloaded from their Internet Archive copies.

Open Library (https://openlibrary.org/dev/docs/restful_api) catalogues
works and their editions; an edition with an ``ocaid`` has a scan on
the Internet Archive.  For each configured author record the ingestor
walks ``/authors/<id>/works.json``, then each work's
``/works/<id>/editions.json``, and stores one CouchDB document per
scan (``ia_identifier``), holding the scan's PDF as article.pdf.

Open Library often holds one person under several author records
(Elias Magnus Fries: OL158825A, OL7281580A, OL6004401A, ...), so
``author_ids`` is a list; a work or scan reached twice is visited once.
``work_ids`` optionally narrows the ingest to chosen works.

Every edition and every scan is ingested: other scans of a work are a
fallback for a bad scan, and later editions carry the author's
revisions.  Duplicate elimination happens further up the stack, not
here (Trello #405).

Open Library's ``/search`` is disallowed by its robots.txt; only the
author, work and edition JSON is used.

Before anything is downloaded, a scan must be downloadable (IA's
metadata names ``<ocaid>.pdf``, not private, and the item is not
access-restricted, i.e. not a lending-library book) and its rights
approved by ``data/approved_licenses.json``: IA's ``licenseurl``, then
``possible-copyright-status``, with the public-domain-by-date rule
applied to the edition's year.

The PDF URL, ``https://archive.org/download/<ocaid>/<ocaid>.pdf``, is
the one BhlIngestor stores for the same scan, so the same file already
held from BHL (same document ``_id``) is not stored twice.
"""

from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from .ingestor import Ingestor
from .licenses import LicensePolicy

License = Tuple[Optional[str], Optional[str], bool]


class OpenLibraryIngestor(Ingestor):
    """Ingestor for the Internet Archive scans of one author's works,
    as catalogued by Open Library."""

    BASE_URL = 'https://openlibrary.org'
    IA_DOWNLOAD = 'https://archive.org/download'
    IA_METADATA = 'https://archive.org/metadata'
    PAGE_SIZE = 100

    author_ids: List[str]
    work_ids: Optional[Set[str]]
    license_policy: LicensePolicy
    limit: Optional[int]
    dry_run: bool

    def __init__(
        self,
        author_ids: Optional[List[str]] = None,
        work_ids: Optional[List[str]] = None,
        license_policy: Optional[LicensePolicy] = None,
        limit: Optional[int] = None,
        dry_run: bool = False,
        **kwargs: Any
    ) -> None:
        """
        Args:
            author_ids: Open Library author ids (``OL158825A``, or the
                key ``/authors/OL158825A``); at least one.
            work_ids: Ingest only these works (``OL1487037W`` or
                ``/works/OL1487037W``).  None keeps every work.
            license_policy: Approved-licence policy; default the shipped
                ``approved_licenses.json``.
            limit: Stop after this many scans are stored.
            dry_run: Decide and report; download and write nothing.
            **kwargs: Base class arguments (db, user_agent, robot_parser...)

        Raises:
            ValueError: no author id, or an id that is not an Open
                Library author (``OL<n>A``) or work (``OL<n>W``) id.
        """
        raise NotImplementedError

    @staticmethod
    def normalize_id(raw: str, kind: str) -> str:
        """
        The bare Open Library id (``OL158825A``) from an id or key.

        Args:
            raw: ``OL158825A``, ``/authors/OL158825A`` or
                ``https://openlibrary.org/authors/OL158825A``.
            kind: ``'A'`` (author), ``'W'`` (work) or ``'M'`` (edition).

        Raises:
            ValueError: ``raw`` is not an id of that kind.
        """
        raise NotImplementedError

    def ingest(self) -> None:
        """Store every approved, downloadable scan of the authors'
        works, up to ``limit``."""
        raise NotImplementedError

    def api(self, path: str, **params: Any) -> Optional[Dict[str, Any]]:
        """
        GET ``BASE_URL + path`` (a ``.json`` path) and return the reply.

        Returns None on a robots denial, a transport or HTTP error, or a
        reply that is not a JSON object.
        """
        raise NotImplementedError

    def _paged(self, path: str) -> Iterator[Dict[str, Any]]:
        """Every entry of a paged Open Library list (``entries``),
        following ``links.next``; stops at the first failed page."""
        raise NotImplementedError

    def author_works(self, author_id: str) -> Iterator[Dict[str, Any]]:
        """The author's works (``/authors/<id>/works.json``)."""
        raise NotImplementedError

    def work_editions(self, work_id: str) -> Iterator[Dict[str, Any]]:
        """The work's editions (``/works/<id>/editions.json``)."""
        raise NotImplementedError

    def author_name(self, author_id: str) -> Optional[str]:
        """An author record's ``name`` (cached); None if it cannot be
        fetched."""
        raise NotImplementedError

    def scans(self) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """
        Yield (work, edition) for each edition with an ``ocaid``, lazily
        so ``limit`` saves requests.

        Each work is visited once across all ``author_ids``, and each
        scan (ocaid) yielded once; works outside ``work_ids`` are
        skipped without fetching their editions.
        """
        raise NotImplementedError

    def ia_record(self, identifier: str) -> Optional[Dict[str, Any]]:
        """IA's metadata API reply for a scan; None if the lookup
        fails."""
        raise NotImplementedError

    @staticmethod
    def unavailable_reason(
        reply: Dict[str, Any], identifier: str
    ) -> Optional[str]:
        """
        Why a scan cannot be downloaded, or None if it can.

        Not downloadable: an empty reply (no such item), an
        access-restricted (lending) item, or no public
        ``<identifier>.pdf``.
        """
        raise NotImplementedError

    @staticmethod
    def edition_year(
        edition: Dict[str, Any], ia_meta: Optional[Dict[str, Any]] = None
    ) -> Optional[int]:
        """The first four-digit year in the edition's ``publish_date``,
        else in IA's ``date``; None if neither has one."""
        raise NotImplementedError

    def scan_license(
        self, edition: Dict[str, Any], ia_meta: Dict[str, Any]
    ) -> License:
        """(license_id, raw, approved) from IA's ``licenseurl``, then
        ``possible-copyright-status``, dated by ``edition_year``."""
        raise NotImplementedError

    def pdf_url(self, identifier: str) -> str:
        """The IA PDF of a scan (the URL BhlIngestor stores too)."""
        raise NotImplementedError

    def edition_doc(
        self,
        work: Dict[str, Any],
        edition: Dict[str, Any],
        ia_reply: Dict[str, Any],
        verdict: License,
    ) -> Dict[str, Any]:
        """
        The CouchDB document for one scan (no _id or timestamps).

        Fields: title (``full_title``, else title and subtitle),
        author (the edition's author names, else the work's), year,
        publish_date, publisher, publisher_place, language (codes),
        itemtype ``'volume'``, ol_work_id, ol_edition_id, ia_identifier,
        pdf_url, url and human_url (the Open Library edition page),
        source ``'openlibrary'``, license_id, license_raw, and IA's
        provenance (``parse_ia_metadata``: ia_contributor, ia_scan_date,
        ia_image_count, ia_pdf_md5...).
        """
        raise NotImplementedError

    def _ingest_edition(
        self, work: Dict[str, Any], edition: Dict[str, Any]
    ) -> bool:
        """
        Ingest one scan; True if it was stored (or would be, in a dry
        run).

        Skipped: already stored, IA metadata unavailable, not
        downloadable, licence not approved, download failed or not a
        PDF, or md5 differing from IA's.
        """
        raise NotImplementedError

    def _store(self, doc: Dict[str, Any], pdf_bytes: bytes) -> None:
        """Save ``doc`` (new, ``_id`` uuid5 of its pdf_url) and attach
        ``pdf_bytes`` as article.pdf."""
        raise NotImplementedError
