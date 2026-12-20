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

import hashlib
import re
from io import BytesIO
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from uuid import NAMESPACE_URL, uuid5

from .bhl import parse_ia_metadata
from .ingestor import Ingestor
from .licenses import LicensePolicy
from .timestamps import set_timestamps

License = Tuple[Optional[str], Optional[str], bool]

# An Open Library id (OL<digits><kind>) as a whole path segment.
_OL_ID = re.compile(r'(?:^|/)(OL\d+([AWM]))(?:/|$)')


class OpenLibraryIngestor(Ingestor):
    """Ingestor for the Internet Archive scans of one author's works,
    as catalogued by Open Library."""

    SUPPORTS_DRY_RUN = True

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
        super().__init__(**kwargs)
        if not author_ids:
            raise ValueError(
                'OpenLibraryIngestor needs at least one author id.')
        self.author_ids = [self.normalize_id(a, 'A') for a in author_ids]
        self.work_ids = ({self.normalize_id(w, 'W') for w in work_ids}
                         if work_ids is not None else None)
        self.license_policy = (license_policy if license_policy is not None
                               else LicensePolicy.default())
        self.limit = limit
        self.dry_run = dry_run
        self._author_names: Dict[str, str] = {}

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
        found = _OL_ID.search(str(raw or '').strip())
        if found is None or found.group(2) != kind:
            raise ValueError(
                f"{raw!r} is not an Open Library OL<n>{kind} id")
        return found.group(1)

    def ingest(self) -> None:
        """Store every approved, downloadable scan of the authors'
        works, up to ``limit``."""
        stored = 0
        scans = self.scans()
        while self.limit is None or stored < self.limit:
            try:
                work, edition = next(scans)
            except StopIteration:
                return
            if self._ingest_edition(work, edition):
                stored += 1
        if self.verbosity >= 2:
            print(f"Reached limit of {self.limit}")

    def api(self, path: str, **params: Any) -> Optional[Dict[str, Any]]:
        """
        GET ``BASE_URL + path`` (a ``.json`` path) and return the reply.

        Returns None on a robots denial, a transport or HTTP error, or a
        reply that is not a JSON object.
        """
        url = self.BASE_URL + path
        if not self.robot_parser.can_fetch(self.user_agent, url):
            if self.verbosity >= 1:
                print(f"Robot permission denied {url}")
            return None
        try:
            response = self.http_client.get(url, params=params or None)
        except Exception as e:
            if self.verbosity >= 1:
                print(f"  Open Library {path} failed ({type(e).__name__})")
            return None
        if response.status_code != 200:
            if self.verbosity >= 1:
                print(f"  Open Library {path} failed "
                      f"(HTTP {response.status_code})")
            return None
        try:
            reply = response.json()
        except ValueError:
            if self.verbosity >= 1:
                print(f"  Open Library {path} reply was not JSON")
            return None
        return reply if isinstance(reply, dict) else None

    def _paged(self, path: str) -> Iterator[Dict[str, Any]]:
        """Every entry of a paged Open Library list (``entries``),
        following ``links.next``; stops at the first failed page."""
        page = self.api(path, limit=self.PAGE_SIZE)
        followed: Set[str] = set()
        while page is not None:
            for entry in page.get('entries') or []:
                if isinstance(entry, dict):
                    yield entry
            link = (page.get('links') or {}).get('next')
            if not link or link in followed:
                return
            followed.add(link)
            page = self.api(link)

    def author_works(self, author_id: str) -> Iterator[Dict[str, Any]]:
        """The author's works (``/authors/<id>/works.json``)."""
        return self._paged(f'/authors/{author_id}/works.json')

    def work_editions(self, work_id: str) -> Iterator[Dict[str, Any]]:
        """The work's editions (``/works/<id>/editions.json``)."""
        return self._paged(f'/works/{work_id}/editions.json')

    def author_name(self, author_id: str) -> Optional[str]:
        """An author record's ``name`` (cached); None if it cannot be
        fetched."""
        if author_id not in self._author_names:
            record = self.api(f'/authors/{author_id}.json')
            name = (record or {}).get('name')
            if not name:
                return None
            self._author_names[author_id] = str(name)
        return self._author_names[author_id]

    def scans(self) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """
        Yield (work, edition) for each edition with an ``ocaid``, lazily
        so ``limit`` saves requests.

        Each work is visited once across all ``author_ids``, and each
        scan (ocaid) yielded once; works outside ``work_ids`` are
        skipped without fetching their editions.
        """
        seen_works: Set[str] = set()
        seen_scans: Set[str] = set()
        for author_id in self.author_ids:
            for work in self.author_works(author_id):
                try:
                    work_id = self.normalize_id(work.get('key', ''), 'W')
                except ValueError:
                    continue
                if work_id in seen_works:
                    continue
                seen_works.add(work_id)
                if self.work_ids is not None and work_id not in self.work_ids:
                    if self.verbosity >= 3:
                        print(f"Open Library {work_id}: skipped, not in "
                              f"work_ids ({work.get('title')!r})")
                    continue
                for edition in self.work_editions(work_id):
                    ocaid = str(edition.get('ocaid') or '').strip()
                    if not ocaid or ocaid in seen_scans:
                        continue
                    seen_scans.add(ocaid)
                    yield work, edition

    def ia_record(self, identifier: str) -> Optional[Dict[str, Any]]:
        """IA's metadata API reply for a scan; None if the lookup
        fails."""
        url = f"{self.IA_METADATA}/{identifier}"
        try:
            response = self._get_with_rate_limit(url)
        except Exception as e:
            if self.verbosity >= 1:
                print(f"  IA metadata failed for {identifier} "
                      f"({type(e).__name__})")
            return None
        if response.status_code != 200:
            if self.verbosity >= 1:
                print(f"  IA metadata failed for {identifier} "
                      f"(HTTP {response.status_code})")
            return None
        try:
            reply = response.json()
        except ValueError:
            return None
        return reply if isinstance(reply, dict) else None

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
        meta = reply.get('metadata') if isinstance(reply, dict) else None
        if not meta:
            return 'no such Internet Archive item'
        if str(meta.get('access-restricted-item') or '').lower() == 'true':
            return 'access-restricted (lending library) item'
        for entry in reply.get('files') or []:
            if entry.get('name') == f'{identifier}.pdf':
                if str(entry.get('private') or '').lower() == 'true':
                    return f'{identifier}.pdf is private'
                return None
        return f'no PDF ({identifier}.pdf) in the item'

    @staticmethod
    def edition_year(
        edition: Dict[str, Any], ia_meta: Optional[Dict[str, Any]] = None
    ) -> Optional[int]:
        """The first four-digit year in the edition's ``publish_date``,
        else in IA's ``date``; None if neither has one."""
        for raw in (edition.get('publish_date'),
                    (ia_meta or {}).get('date')):
            found = re.search(r'\d{4}', str(raw or ''))
            if found:
                return int(found.group(0))
        return None

    def scan_license(
        self, edition: Dict[str, Any], ia_meta: Dict[str, Any]
    ) -> License:
        """(license_id, raw, approved) from IA's ``licenseurl``, then
        ``possible-copyright-status``, dated by ``edition_year``."""
        return self.license_policy.evaluate(
            [ia_meta.get('licenseurl'),
             ia_meta.get('possible-copyright-status')],
            year=self.edition_year(edition, ia_meta))

    def pdf_url(self, identifier: str) -> str:
        """The IA PDF of a scan (the URL BhlIngestor stores too)."""
        return f"{self.IA_DOWNLOAD}/{identifier}/{identifier}.pdf"

    def _author_names_for(
        self, work: Dict[str, Any], edition: Dict[str, Any]
    ) -> Optional[str]:
        """The edition's author names, else the work's, '; '-joined."""
        keys = [a.get('key') for a in edition.get('authors') or []
                if isinstance(a, dict)]
        if not any(keys):
            keys = [(a.get('author') or {}).get('key')
                    for a in work.get('authors') or []
                    if isinstance(a, dict)]
        names: List[str] = []
        for key in keys:
            try:
                author_id = self.normalize_id(key or '', 'A')
            except ValueError:
                continue
            name = self.author_name(author_id)
            if name and name not in names:
                names.append(name)
        return '; '.join(names) or None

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
        ocaid = str(edition.get('ocaid') or '').strip()
        title = edition.get('full_title')
        if not title:
            title = edition.get('title')
            if title and edition.get('subtitle'):
                title = f"{title}: {edition['subtitle']}"
        year = self.edition_year(edition, ia_reply.get('metadata'))
        edition_id = self.normalize_id(edition.get('key', ''), 'M')
        page = f"{self.BASE_URL}/books/{edition_id}"
        languages = [str(lang.get('key') or '').rsplit('/', 1)[-1]
                     for lang in edition.get('languages') or []
                     if isinstance(lang, dict)]
        doc: Dict[str, Any] = {
            'title': title,
            'author': self._author_names_for(work, edition),
            'year': str(year) if year is not None else None,
            'publish_date': edition.get('publish_date'),
            'publisher': '; '.join(edition.get('publishers') or []) or None,
            'publisher_place': '; '.join(
                edition.get('publish_places') or []) or None,
            'language': '; '.join(lang for lang in languages if lang)
            or None,
            'itemtype': 'volume',
            'ol_work_id': self.normalize_id(work.get('key', ''), 'W'),
            'ol_edition_id': edition_id,
            'ia_identifier': ocaid,
            'pdf_url': self.pdf_url(ocaid),
            'url': page,
            'human_url': page,
            'source': 'openlibrary',
            'license_id': verdict[0],
            'license_raw': verdict[1],
        }
        doc.update(parse_ia_metadata(ia_reply, ocaid))
        return doc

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
        ocaid = str(edition.get('ocaid') or '').strip()

        def skip(reason: str) -> bool:
            if self.verbosity >= 2:
                print(f"Open Library scan {ocaid}: skipped, {reason}")
            return False

        pdf_url = self.pdf_url(ocaid)
        if self._is_url_ingested(pdf_url):
            return skip(f"already stored ({pdf_url})")
        reply = self.ia_record(ocaid)
        if reply is None:
            return skip('no Internet Archive metadata')
        reason = self.unavailable_reason(reply, ocaid)
        if reason is not None:
            return skip(reason)
        verdict = self.scan_license(edition, reply.get('metadata') or {})
        if not verdict[2]:
            return skip(f"licence not approved "
                        f"({verdict[0] or verdict[1]!r})")
        if self.dry_run:
            if self.verbosity >= 2:
                print(f"[dry run] {pdf_url} (licence {verdict[0]})")
            return True

        try:
            response = self._get_with_rate_limit(pdf_url)
        except Exception as e:
            return skip(f"download failed ({type(e).__name__})")
        if response.status_code != 200:
            return skip(f"download failed (HTTP {response.status_code})")
        pdf_bytes: bytes = response.content
        if not pdf_bytes.startswith(b'%PDF'):
            return skip('download is not a PDF')

        doc = self.edition_doc(work, edition, reply, verdict)
        expected_md5 = doc.get('ia_pdf_md5')
        if expected_md5 and hashlib.md5(pdf_bytes).hexdigest() != expected_md5:
            return skip('download does not match IA\'s md5 (corrupt or '
                        'truncated); a rerun retries it')
        if self.verbosity >= 2:
            print(f"Adding {pdf_url} ({doc.get('title')!r})")
        self._store(doc, pdf_bytes)
        return True

    def _store(self, doc: Dict[str, Any], pdf_bytes: bytes) -> None:
        """Save ``doc`` (new, ``_id`` uuid5 of its pdf_url) and attach
        ``pdf_bytes`` as article.pdf."""
        doc['_id'] = uuid5(NAMESPACE_URL, doc['pdf_url']).hex
        set_timestamps(doc, is_new=True)
        self.db.save(doc)
        self.db.put_attachment(doc, BytesIO(pdf_bytes), 'article.pdf',
                               'application/pdf')
