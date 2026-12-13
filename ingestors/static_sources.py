"""Skeleton: the per-database record of finished static sources (the
rename of closed_sources.py)."""
from .closed_sources import (  # noqa: F401
    CHANGED, DONE, FAILED, PENDING, STATE_DOC_ID, entry_hash,
    ClosedSourceState as StaticSourceState)
