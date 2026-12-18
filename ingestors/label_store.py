"""
The label store (E6-3b-3, Experiment 6 plan §8.11 items 2 and 7).

Labels on document-model blocks, kept apart from the documents they
label.  A record holds one layer's labels for one document, from one
origin, in one label-set version, so each layer is edited one version
at a time (operator, 2026-12-17).  Its id is
``<ingest id>:<origin>:<label set>:<layer>``.

A label names its block by index and by a digest of the block's text,
so a label can be checked against the document it was made on: labels
are never a block's only identity.  The record names the document by
the structure record it was transferred onto (PDF digest, reader and
reader version), and the source file by its sha256 digest.

Blocks the transfer could not label (two labels, unaligned, damaged)
go to one review record per document (layer ``review``), with the
hand spans no block took.

Layers are the label set's projections other than ``active``: every
tag belongs to exactly one.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from ingestors.document_model import Document
from ingestors.hand_transfer import Transfer
from skol_classifier.label_set import LabelSet

LABEL_STORE_DB = 'skol_label_store'
HAND_V2 = 'hand-v2'
REVIEW_LAYER = 'review'
# The projection that spans every layer, so names no layer.
ALL_LAYERS = 'active'

# plan_import's answers.
WRITE = 'write'
SKIP = 'skip'
CONFLICT = 'conflict'


def layers(label_set: LabelSet) -> List[str]:
    """The label set's layers, in its projection order."""
    raise NotImplementedError


def layer_of(label_set: LabelSet, tag: str) -> str:
    """The one layer ``tag`` belongs to.

    Raises:
        ValueError: when ``tag`` is in no layer, or in more than one.
    """
    raise NotImplementedError


def text_digest(text: str) -> str:
    """The digest that names a block's text in a label."""
    raise NotImplementedError


def record_id(ingest_id: str, origin: str, label_set: str,
              layer: str) -> str:
    """The id of one layer's record."""
    raise NotImplementedError


def hand_records(ingest_id: str, document: Document,
                 document_record: Mapping[str, Any], result: Transfer, *,
                 label_set: LabelSet, training_id: str,
                 source_digest: str, golden: bool,
                 recorded_at: str) -> List[Dict[str, Any]]:
    """One record per layer, then the review record, for one hand
    file transferred onto ``document``.  ``document_record`` is the
    document's structure-store record."""
    raise NotImplementedError


def plan_import(existing: Optional[Mapping[str, Any]],
                record: Mapping[str, Any]) -> str:
    """WRITE a new record, SKIP one already imported from the same
    source file onto the same document, CONFLICT otherwise: after the
    import the store holds the edits, so a changed source never
    overwrites it."""
    raise NotImplementedError
