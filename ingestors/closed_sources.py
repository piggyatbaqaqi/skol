"""Which closed sources this database has finished ingesting.

A *closed* source is one that is not expected to grow (a single work, a
ceased journal): ``'closed': True`` in its ``PublicationRegistry.SOURCES``
entry.  Instead of a cron line each, ``bin/ingest --closed`` sweeps
every closed source this database has not finished, and this module
keeps the record of what is finished.

The record lives in the ingest database itself, as the ``_local``
document ``_local/closed-sources``: "done" then means done *in this
database*.  ``_local`` documents are not replicated, so a database
pulled from another machine sweeps once and finds everything stored,
rather than trusting the other machine's record.

A source is done when a run of it finished with no failures (see
``Ingestor.failures``) under the registry entry it has now: each record
keeps a hash of the entry, so editing a source makes it pending again.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

STATE_DOC_ID = '_local/closed-sources'

DONE = 'done'
FAILED = 'failed'
PENDING = 'pending'
CHANGED = 'changed'


def entry_hash(config: Dict[str, Any]) -> str:
    """A stable digest of a registry entry (independent of key order)."""
    raise NotImplementedError


class ClosedSourceState:
    """The per-database record of finished closed sources."""

    def __init__(self, db: Any) -> None:
        raise NotImplementedError

    def status_of(self, key: str, config: Dict[str, Any]) -> str:
        """DONE, FAILED, PENDING (never run) or CHANGED (done under an
        earlier registry entry)."""
        raise NotImplementedError

    def pending(self, sources: Dict[str, Dict[str, Any]]) -> List[str]:
        """Keys of the sources not DONE, in the order given."""
        raise NotImplementedError

    def record(self, key: str, config: Dict[str, Any],
               failures: List[str], when: datetime) -> None:
        """Record a finished run: DONE with no failures, else FAILED."""
        raise NotImplementedError

    def save(self) -> None:
        """Write the record back to the database."""
        raise NotImplementedError

    def rows(self, sources: Dict[str, Dict[str, Any]]
             ) -> List[Dict[str, Any]]:
        """One row per source for ``--closed --status``: key, status,
        when, failures."""
        raise NotImplementedError
