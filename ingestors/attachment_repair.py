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
* **Anything else** (HTML, an Elsevier metadata stub, empty or
  unrecognised content) is removed.

Each repair appends an entry to the document's ``attachment_repairs``
list.  Nothing is written unless ``write`` is set.  The search for a PDF
is not re-run here: re-running the ingest for the affected publications
does that, because the Crossref ingestor searches again for any document
without an ``article.pdf``.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

CARD = 'Y4Anwky7'
SOURCE = 'article.pdf'
REPAIRS_FIELD = 'attachment_repairs'

#: Bytes read first; a document is only read in full if they aren't %PDF.
HEAD_BYTES = 65536

MOVED = 'moved'
REMOVED = 'removed'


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
    raise NotImplementedError('Y4Anwky7 repair')


def apply_repair(doc: Dict[str, Any], plan: Dict[str, Any],
                 now: str) -> Dict[str, Any]:
    """The repair entry for ``plan``, appended to ``doc``'s
    ``attachment_repairs``; ``doc``'s ``article.pdf`` stub is removed
    from ``_attachments``.  ``doc`` is changed in place and not saved.

    The entry: ``date`` (``now``), ``card``, ``action``, ``kind``,
    ``from`` (``article.pdf``), ``to``, and the removed attachment's
    ``digest`` and ``length``.
    """
    raise NotImplementedError('Y4Anwky7 repair')


def run(db: Any, *, write: bool, now: str,
        doc_ids: Optional[Iterable[str]] = None,
        limit: Optional[int] = None) -> Dict[str, Any]:
    """Check every document (or ``doc_ids``) in ingest database ``db``
    and repair those whose ``article.pdf`` isn't a PDF, writing only if
    ``write``.  ``limit`` caps the documents repaired.

    Returns the counts::

        {'write': bool, 'checked': n, 'pdf': n,
         'repaired': {kind: n}, 'moved_to': {name: n},
         'by_journal': {journal: n}, 'reingest': [issn, ...]}

    ``reingest`` lists the ISSNs of the repaired documents that have no
    PDF now, for re-running the ingest.
    """
    raise NotImplementedError('Y4Anwky7 repair')
