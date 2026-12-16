"""An in-memory stand-in for couchdb-python's Server and Database, for
tests.

It keeps what the structure-OCR code relies on: revisions (a stale
``_rev`` is a conflict), attachment bytes, and CouchDB's rule that
saving a document without ``_attachments`` stubs drops its attachments.
``writes`` counts every change, so a test can prove a database was only
read.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import couchdb


def attachment_digest(data: bytes) -> str:
    """CouchDB's digest of attachment bytes: ``md5-`` and the base64
    MD5."""
    return 'md5-' + base64.b64encode(hashlib.md5(data).digest()).decode()


class Row:
    """A view row: ``id`` and, with ``include_docs``, ``doc``."""

    def __init__(self, doc_id: str, doc: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self.doc = doc


class FakeDatabase:
    """One database."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.writes = 0
        self._docs: Dict[str, Dict[str, Any]] = {}
        self._blobs: Dict[Tuple[str, str], bytes] = {}
        self._revs = itertools.count(1)

    def _next_rev(self) -> str:
        return f'{next(self._revs)}-fake'

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def __len__(self) -> int:
        return len(self._docs)

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._docs))

    def __getitem__(self, doc_id: str) -> Dict[str, Any]:
        if doc_id not in self._docs:
            raise couchdb.ResourceNotFound(('not_found', 'missing'))
        return copy.deepcopy(self._docs[doc_id])

    def get(self, doc_id: str, default: Any = None) -> Any:
        return self[doc_id] if doc_id in self._docs else default

    def save(self, doc: Dict[str, Any]) -> Tuple[str, str]:
        """Store ``doc``; like couchdb-python, set its ``_id`` and
        ``_rev`` in place."""
        doc_id = doc.setdefault('_id', f'id-{len(self._docs) + 1}')
        current = self._docs.get(doc_id)
        if current is not None and doc.get('_rev') != current['_rev']:
            raise couchdb.ResourceConflict(('conflict', doc_id))
        if current is None and doc.get('_rev'):
            raise couchdb.ResourceConflict(('conflict', doc_id))
        stored = copy.deepcopy(doc)
        kept = set(stored.get('_attachments', {}))
        for key in [k for k in self._blobs if k[0] == doc_id]:
            if key[1] not in kept:
                del self._blobs[key]
        if current is not None:
            stored['_attachments'] = {
                name: meta
                for name, meta in current.get('_attachments', {}).items()
                if name in kept}
        if not stored.get('_attachments'):
            stored.pop('_attachments', None)
        doc['_rev'] = stored['_rev'] = self._next_rev()
        self._docs[doc_id] = stored
        self.writes += 1
        return doc_id, doc['_rev']

    def put_attachment(self, doc: Dict[str, Any],
                       content: Union[bytes, str, Any], filename: str,
                       content_type: str = 'application/octet-stream'
                       ) -> None:
        """Attach ``content`` to ``doc``; update ``doc['_rev']``."""
        doc_id = doc['_id']
        current = self._docs.get(doc_id)
        if current is None or doc.get('_rev') != current['_rev']:
            raise couchdb.ResourceConflict(('conflict', doc_id))
        if isinstance(content, str):
            data = content.encode('utf-8')
        elif isinstance(content, bytes):
            data = content
        else:
            data = content.read()
        self._blobs[(doc_id, filename)] = data
        current.setdefault('_attachments', {})[filename] = {
            'content_type': content_type, 'length': len(data), 'stub': True,
            'digest': attachment_digest(data)}
        doc['_rev'] = current['_rev'] = self._next_rev()
        doc['_attachments'] = copy.deepcopy(current['_attachments'])
        self.writes += 1

    def get_attachment(self, doc_id: str, filename: str
                       ) -> Optional[io.BytesIO]:
        data = self._blobs.get((doc_id, filename))
        return None if data is None else io.BytesIO(data)

    def view(self, name: str, include_docs: bool = False,
             **_options: Any) -> List[Row]:
        """``_all_docs`` only."""
        if name != '_all_docs':
            raise NotImplementedError(name)
        return [Row(doc_id, self[doc_id] if include_docs else None)
                for doc_id in sorted(self._docs)]


class FakeServer:
    """Databases by name."""

    def __init__(self) -> None:
        self._dbs: Dict[str, FakeDatabase] = {}

    def __contains__(self, name: str) -> bool:
        return name in self._dbs

    def __getitem__(self, name: str) -> FakeDatabase:
        if name not in self._dbs:
            raise couchdb.ResourceNotFound(('not_found', name))
        return self._dbs[name]

    def create(self, name: str) -> FakeDatabase:
        if name in self._dbs:
            raise couchdb.PreconditionFailed(('file_exists', name))
        self._dbs[name] = FakeDatabase(name)
        return self._dbs[name]
