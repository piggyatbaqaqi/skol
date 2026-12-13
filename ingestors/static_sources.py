"""Which static sources this database has finished ingesting.

A *static* source is one that is not expected to grow (a single work, a
ceased journal): ``'static': True`` in its ``PublicationRegistry.SOURCES``
entry.  Instead of a cron line each, ``bin/ingest --static`` sweeps
every static source this database has not finished, and this module
keeps the record of what is finished.

The record lives in the ingest database itself, as the ``_local``
document ``_local/static-sources``: "done" then means done *in this
database*.  ``_local`` documents are not replicated, so a database
pulled from another machine sweeps once and finds everything stored,
rather than trusting the other machine's record.

A source is done when a run of it finished with no failures (see
``Ingestor.failures``) under the registry entry it has now and the same
*context*: whatever else decides what a run stores, such as the licence
policy.  Each record keeps a hash of both, so editing a source, or the
policy, makes it pending again.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

STATE_DOC_ID = '_local/static-sources'

DONE = 'done'
FAILED = 'failed'
PENDING = 'pending'
CHANGED = 'changed'


def entry_hash(config: Dict[str, Any]) -> str:
    """A stable digest of a registry entry (independent of key order)."""
    text = json.dumps(config, sort_keys=True, default=str,
                      separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class StaticSourceState:
    """The per-database record of finished static sources."""

    def __init__(self, db: Any,
                 context: Optional[Dict[str, Any]] = None) -> None:
        self.db = db
        self.context = context
        doc = db.get(STATE_DOC_ID)
        self.doc: Dict[str, Any] = (
            doc if doc is not None else {'_id': STATE_DOC_ID})
        self.doc.setdefault('sources', {})

    def _hash(self, config: Dict[str, Any]) -> str:
        """The entry's hash, with the context when there is one (no
        context hashes the entry alone)."""
        if self.context is None:
            return entry_hash(config)
        return entry_hash({'entry': config, 'context': self.context})

    @property
    def _records(self) -> Dict[str, Dict[str, Any]]:
        records: Dict[str, Dict[str, Any]] = self.doc['sources']
        return records

    def status_of(self, key: str, config: Dict[str, Any]) -> str:
        """DONE, FAILED, PENDING (never run) or CHANGED (done under an
        earlier registry entry)."""
        record = self._records.get(key)
        if record is None:
            return PENDING
        if record.get('hash') != self._hash(config):
            return CHANGED
        return FAILED if record.get('status') == FAILED else DONE

    def pending(self, sources: Dict[str, Dict[str, Any]]) -> List[str]:
        """Keys of the sources not DONE, in the order given."""
        return [key for key, config in sources.items()
                if self.status_of(key, config) != DONE]

    def record(self, key: str, config: Dict[str, Any],
               failures: List[str], when: datetime) -> None:
        """Record a finished run: DONE with no failures, else FAILED."""
        self._records[key] = {
            'hash': self._hash(config),
            'status': FAILED if failures else DONE,
            'when': when.isoformat(),
            'failures': list(failures),
        }

    def save(self) -> None:
        """Write the record back to the database (``save`` sets the new
        ``_rev`` on the document, so saving again does not conflict)."""
        self.db.save(self.doc)

    def rows(self, sources: Dict[str, Dict[str, Any]]
             ) -> List[Dict[str, Any]]:
        """One row per source for ``--static --status``: key, status,
        when, failures."""
        rows = []
        for key, config in sources.items():
            record = self._records.get(key) or {}
            rows.append({'key': key,
                         'status': self.status_of(key, config),
                         'when': record.get('when'),
                         'failures': list(record.get('failures') or [])})
        return rows
