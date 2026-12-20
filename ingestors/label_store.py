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

import hashlib
from typing import Any, Dict, List, Mapping, Optional

from ingestors.document_model import Document
from ingestors.hand_transfer import LABELLED, NO_TEXT, Transfer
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
REPLACE = 'replace'
# A record field an editor of the store sets; --replace never
# overwrites a record that has it.
EDITED_AT = 'edited_at'

# Characters of a text digest kept in a label.
DIGEST_LENGTH = 16


def layers(label_set: LabelSet) -> List[str]:
    """The label set's layers, in its projection order."""
    return [name for name in label_set.projections if name != ALL_LAYERS]


def layer_of(label_set: LabelSet, tag: str) -> str:
    """The one layer ``tag`` belongs to.

    Raises:
        ValueError: when ``tag`` is in no layer, or in more than one.
    """
    found = [name for name in layers(label_set)
             if tag in label_set.projections[name].members]
    if len(found) != 1:
        raise ValueError(
            f'{tag!r} is in {len(found)} layers of label set '
            f'{label_set.version} ({", ".join(found) or "none"}); '
            'it needs exactly one')
    return found[0]


def text_digest(text: str) -> str:
    """The digest that names a block's text in a label."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:DIGEST_LENGTH]


def record_id(ingest_id: str, origin: str, label_set: str,
              layer: str) -> str:
    """The id of one layer's record."""
    return f'{ingest_id}:{origin}:{label_set}:{layer}'


def hand_records(ingest_id: str, document: Document,
                 document_record: Mapping[str, Any], result: Transfer, *,
                 label_set: LabelSet, training_id: str,
                 source_digest: str, golden: bool,
                 recorded_at: str) -> List[Dict[str, Any]]:
    """One record per layer, then the review record, for one hand
    file transferred onto ``document``.  ``document_record`` is the
    document's structure-store record."""
    provenance = document_record.get('provenance') or {}
    common: Dict[str, Any] = {
        'origin': HAND_V2,
        'label_set': label_set.version,
        'label_set_digest': label_set.digest,
        'ingest_id': ingest_id,
        'training_id': training_id,
        'source_digest': source_digest,
        'document': {
            'pdf_digest': document_record.get('pdf_digest'),
            'route': document_record.get('route'),
            'reader': provenance.get('reader'),
            'reader_version': provenance.get('reader_version'),
        },
        'golden': golden,
        'recorded_at': recorded_at,
    }

    def digest(index: int) -> str:
        return text_digest(document.blocks[index].text)

    names = layers(label_set)
    labels: Dict[str, List[Dict[str, Any]]] = {name: [] for name in names}
    review: List[Dict[str, Any]] = []
    for block in result.blocks:
        if block.outcome == LABELLED:
            assert block.label is not None
            labels[layer_of(label_set, block.label)].append(
                {'block': block.index, 'text_digest': digest(block.index),
                 'label': block.label})
        elif block.outcome != NO_TEXT:
            review.append({
                'block': block.index, 'text_digest': digest(block.index),
                'outcome': block.outcome,
                'shares': [[label, share] for label, share in block.shares],
                'aligned': block.aligned})
    records = [dict(common, _id=record_id(ingest_id, HAND_V2,
                                          label_set.version, name),
                    layer=name, labels=labels[name])
               for name in names]
    records.append(dict(
        common,
        _id=record_id(ingest_id, HAND_V2, label_set.version, REVIEW_LAYER),
        layer=REVIEW_LAYER, blocks=review,
        orphans=[{'start': span.start, 'end': span.end,
                  'label': span.label,
                  'text': result.hand_text[span.start:span.end]}
                 for span in result.orphans],
        page_markers=len(result.page_markers)))
    return records


def plan_import(existing: Optional[Mapping[str, Any]],
                record: Mapping[str, Any], *, replace: bool = False
                ) -> str:
    """WRITE a new record, SKIP one already imported from the same
    source file onto the same document, CONFLICT otherwise: once the
    store holds edits, a changed source never overwrites them.  With
    ``replace``, a changed record is REPLACEd unless it carries
    ``EDITED_AT``, so corrections made in the source files get in."""
    if existing is None:
        return WRITE
    if (existing.get('source_digest') == record.get('source_digest')
            and existing.get('document') == record.get('document')):
        return SKIP
    if replace and not existing.get(EDITED_AT):
        return REPLACE
    return CONFLICT
