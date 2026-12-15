"""
What a downloaded "article" actually is (Trello Y4Anwky7).

Publishers and resolvers often answer a PDF request with something else:
a bot check, a "Preparing to download" page, a landing page, or an XML
document.  ``download_kind`` names it, so a caller stores only real PDFs
and useful XML, and counts the rest as failed downloads.
"""
from __future__ import annotations

import re
from typing import Optional

PDF = 'pdf'
XML = 'xml'
HTML = 'html'
ELSEVIER_STUB = 'elsevier-stub'
#: PDF body and trailer without its first bytes: no %PDF header, but it
#: ends %%EOF.  PyMuPDF rebuilds such files; 6 found in skol_dev.
PDF_DAMAGED = 'pdf-damaged'
EMPTY = 'empty'
UNKNOWN = 'unknown'

#: Kinds worth storing; everything else is a failed download.
DOCUMENT_KINDS = frozenset({PDF, XML})

_BOM = b'\xef\xbb\xbf'
# Leading XML declaration, processing instructions, comments and DOCTYPE.
_PROLOG = re.compile(
    rb'\s*(?:<\?.*?\?>|<!--.*?-->|<!DOCTYPE[^>\[]*(?:\[.*?\])?\s*>)',
    re.DOTALL | re.IGNORECASE)
_ROOT = re.compile(rb'\s*<([A-Za-z_][\w.:-]*)')


def root_element(content: bytes) -> Optional[str]:
    """The name of the first element in markup content, or None if the
    content doesn't start with markup."""
    head = content[:65536]
    if head.startswith(_BOM):
        head = head[len(_BOM):]
    pos = 0
    while True:
        m = _PROLOG.match(head, pos)
        if m is None or m.end() == pos:
            break
        pos = m.end()
    m = _ROOT.match(head, pos)
    return m.group(1).decode('ascii') if m else None


def download_kind(content: bytes) -> str:
    """One of ``pdf``, ``xml``, ``html``, ``elsevier-stub``, ``empty`` or
    ``unknown``.

    * ``pdf``: starts ``%PDF``.
    * ``html``: markup whose root element is ``html`` (XHTML included).
    * ``elsevier-stub``: Elsevier's ``full-text-retrieval-response`` with
      no ``originalText``, which is what its API returns to a caller not
      entitled to the full text: metadata Crossref already gives us.
    * ``xml``: any other markup.
    """
    if not content.strip():
        return EMPTY
    if content.startswith(b'%PDF'):
        return PDF
    root = root_element(content)
    if root is None:
        return UNKNOWN
    if root.split(':')[-1].lower() == 'html':
        return HTML
    if (root.split(':')[-1] == 'full-text-retrieval-response'
            and b'<originalText' not in content):
        return ELSEVIER_STUB
    return XML
