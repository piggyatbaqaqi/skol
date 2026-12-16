"""
Repair ``article.pdf`` attachments that aren't PDFs (Trello Y4Anwky7).

Until fcca2c2 the Crossref ingestor stored anything it didn't recognise
as ``article.pdf``: bot checks, "Preparing to download" pages, landing
pages and XML.  A document whose download failed therefore looked like a
success, and later runs never searched for its PDF again.

For each document whose ``article.pdf`` isn't a PDF:

* **XML** is moved to ``article.xml``.  If the document already has an
  ``article.xml`` with the same content, the copy is dropped; if the
  content differs, it goes to the next free ``article2.xml``,
  ``article3.xml``, … so both are kept (operator, 2026-12-15).
* **A PDF missing its first bytes** is kept and reported.
* **Anything else** (HTML, an Elsevier metadata stub, empty or
  unrecognised content) is removed.

Each repair appends an entry to the document's ``attachment_repairs``
list.  Nothing is written unless ``write`` is set.  The search for a PDF
is not re-run here: re-running the ingest for the affected publications
does that, because the Crossref ingestor searches again for any document
without an ``article.pdf``.
"""
from __future__ import annotations

import collections
import re
from io import BytesIO
from typing import (
    Any, Callable, Dict, Iterable, List, Mapping, Optional)

from .download_kind import PDF, PDF_DAMAGED, XML, download_kind
from .timestamps import set_timestamps

CARD = 'Y4Anwky7'
SOURCE = 'article.pdf'
REPAIRS_FIELD = 'attachment_repairs'

#: Bytes read first; a document is only read in full if they aren't %PDF.
HEAD_BYTES = 65536

MOVED = 'moved'
REMOVED = 'removed'
XML_DUPLICATE = 'xml-duplicate'

_XML_NAME = re.compile(r'article(\d*)\.xml\Z')


def plan_repair(doc: Dict[str, Any], content: bytes
                ) -> Optional[Dict[str, Any]]:
    """What to do with ``doc``'s ``article.pdf``, whose bytes are
    ``content``; None if it is a PDF (or absent).

    Returns ``{'action', 'kind', 'to'}``: ``action`` is ``moved`` or
    ``removed``; ``kind`` is the download kind (``xml``, ``html``,
    ``elsevier-stub``, ``empty``, ``unknown``) or ``xml-duplicate`` for
    XML identical to an existing ``article.xml``; ``to`` is the new
    attachment name for a move, else None.
    """
    attachments = doc.get('_attachments', {})
    if SOURCE not in attachments:
        return None
    kind = download_kind(content)
    if kind in (PDF, PDF_DAMAGED):
        return None
    if kind != XML:
        return {'action': REMOVED, 'kind': kind, 'to': None}
    digest = attachments[SOURCE].get('digest')
    numbers = set()
    for name, meta in attachments.items():
        m = _XML_NAME.match(name)
        if m is None:
            continue
        if digest is not None and meta.get('digest') == digest:
            return {'action': REMOVED, 'kind': XML_DUPLICATE, 'to': None}
        numbers.add(int(m.group(1) or 1))
    n = 1
    while n in numbers:
        n += 1
    to = 'article.xml' if n == 1 else f'article{n}.xml'
    return {'action': MOVED, 'kind': XML, 'to': to}


def apply_repair(doc: Dict[str, Any], plan: Dict[str, Any],
                 now: str) -> Dict[str, Any]:
    """The repair entry for ``plan``, appended to ``doc``'s
    ``attachment_repairs``; ``doc``'s ``article.pdf`` stub is removed
    from ``_attachments``.  ``doc`` is changed in place and not saved.

    The entry: ``date`` (``now``), ``card``, ``action``, ``kind``,
    ``from`` (``article.pdf``), ``to``, and the removed attachment's
    ``digest`` and ``length``.
    """
    removed = doc.get('_attachments', {}).pop(SOURCE, {})
    entry = {'date': now, 'card': CARD, 'action': plan['action'],
             'kind': plan['kind'], 'from': SOURCE, 'to': plan['to'],
             'digest': removed.get('digest'),
             'length': removed.get('length')}
    doc.setdefault(REPAIRS_FIELD, []).append(entry)
    return entry


# How many checked documents between progress reports.
PROGRESS_EVERY = 1000


def format_progress(progress: Mapping[str, int], elapsed: float) -> str:
    """One progress line: documents checked of the total, the counts
    so far, the rate and the time left at that rate."""
    checked = progress['checked']
    total = progress['total']
    share = 100.0 * checked / total if total else 100.0
    rate = checked / elapsed if elapsed > 0 else 0.0
    if rate > 0:
        seconds = int(round((total - checked) / rate))
        hours, rest = divmod(seconds, 3600)
        left = f'{hours}:{rest // 60:02d}:{rest % 60:02d}'
    else:
        left = '?'
    return (f"checked {checked}/{total} ({share:.1f}%), "
            f"pdf {progress['pdf']}, repair {progress['repair']}, "
            f"damaged {progress['damaged']}; {rate:.1f}/s, {left} left")


def run(db: Any, *, write: bool, now: str,
        doc_ids: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
        progress: Optional[Callable[[Dict[str, int]], None]] = None,
        every: int = PROGRESS_EVERY) -> Dict[str, Any]:
    """Check every document (or ``doc_ids``) in ingest database ``db``
    and repair those whose ``article.pdf`` isn't a PDF, writing only if
    ``write``.  ``limit`` caps the documents repaired.

    Returns the counts::

        {'write': bool, 'checked': n, 'pdf': n,
         'repaired': {kind: n}, 'moved_to': {name: n},
         'by_journal': {journal: n}, 'reingest': [issn, ...],
         'damaged_pdf': [doc_id, ...]}

    ``reingest`` lists the ISSNs of the repaired documents that have no
    PDF now, for re-running the ingest.  ``damaged_pdf`` lists documents
    whose ``article.pdf`` is a PDF missing its first bytes; they are left
    alone for a person to look at (Trello MQUlSNwl).
    """
    ids: List[str] = list(doc_ids) if doc_ids is not None else list(db)
    checked = pdf = 0
    repaired: Dict[str, int] = collections.Counter()
    moved_to: Dict[str, int] = collections.Counter()
    by_journal: Dict[str, int] = collections.Counter()
    reingest = set()
    damaged: List[str] = []
    done = 0
    ids = [i for i in ids if not i.startswith('_design/')]
    reported = 0

    def report() -> None:
        nonlocal reported
        if progress is not None and checked != reported:
            reported = checked
            progress({'checked': checked, 'total': len(ids), 'pdf': pdf,
                      'repair': done, 'damaged': len(damaged)})

    for doc_id in ids:
        if limit is not None and done >= limit:
            break
        if checked and checked % every == 0:
            report()
        doc = db.get(doc_id)
        if doc is None:
            continue
        checked += 1
        if SOURCE not in doc.get('_attachments', {}):
            continue
        content = _read(db, doc_id)
        if content.startswith(b'%PDF'):
            pdf += 1
            continue
        if download_kind(content) == PDF_DAMAGED:
            damaged.append(doc_id)
            continue
        plan = plan_repair(doc, content)
        if plan is None:
            pdf += 1
            continue
        done += 1
        repaired[plan['kind']] += 1
        if plan['to']:
            moved_to[plan['to']] += 1
        by_journal[str(doc.get('journal', ''))] += 1
        reingest.update(_issns(doc))
        if write:
            _write(db, doc, plan, content, now)
    report()
    return {'write': write, 'checked': checked, 'pdf': pdf,
            'repaired': dict(repaired), 'moved_to': dict(moved_to),
            'by_journal': dict(by_journal), 'reingest': sorted(reingest),
            'damaged_pdf': damaged}


def _read(db: Any, doc_id: str) -> bytes:
    """``article.pdf``'s bytes: only the first HEAD_BYTES if they start
    %PDF, else the whole attachment."""
    blob = db.get_attachment(doc_id, SOURCE)
    if blob is None:
        return b''
    try:
        head: bytes = blob.read(HEAD_BYTES)
        if head.startswith(b'%PDF'):
            return head
        rest: bytes = blob.read()
        return head + rest
    finally:
        close = getattr(blob, 'close', None)
        if close is not None:
            close()


def _issns(doc: Dict[str, Any]) -> List[str]:
    issn = doc.get('issn') or []
    if isinstance(issn, str):
        issn = [issn]
    return [str(i) for i in issn if i]


def _write(db: Any, doc: Dict[str, Any], plan: Dict[str, Any],
           content: bytes, now: str) -> None:
    """Add the moved attachment (if any), then save ``doc`` without
    article.pdf and with the repair entry: two revisions.  A run stopped
    between them leaves an identical copy, which the next run drops."""
    if plan['action'] == MOVED:
        db.put_attachment(doc, BytesIO(content), plan['to'],
                          'application/xml')
    apply_repair(doc, plan, now)
    set_timestamps(doc)
    db.save(doc)
