#!/usr/bin/env python3
"""
Report how the OCR engines' own block roles agree with the hand layout
labels in the label store (E6-2's "measure first", Trello m3Cju1oG).

Read-only.  For every document with hand labels, loads its current
structure record, compares each labelled block's engine role with its
hand label (ingestors/layout_agreement.py) through the engine's own
role table (ingestors/layout_roles.py), and prints JSON: scores per
layout tag, per route (engine), overall and per E6-eval split, again
without first-page masthead lines (ISSN, copyright), and again with
captions recognised by their text on top of the engine roles; the
documents whose labels no longer match their blocks (stale) or whose
structure record is gone (missing); and the first disagreements.

Usage::

    layout_agreement_report.py
    layout_agreement_report.py --examples 50
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional

# Allow running as a script: the repo root and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from eval_split import SPLIT_VERSION, split_for  # noqa: E402
from ingestors.label_store import (  # noqa: E402
    HAND_V2, LABEL_STORE_DB, REVIEW_LAYER)
from ingestors.caption_text import (  # noqa: E402
    CAPTION_TAG, is_caption_text)
from ingestors.layout_agreement import (  # noqa: E402
    Comparison, compare, engine_role, merge, scores)
from ingestors.layout_roles import (  # noqa: E402
    first_page, is_masthead, role_tags_for)
from ingestors.structure_store import (  # noqa: E402
    DOCUMENTS_DB, load_document)
from skol_classifier.label_set import LabelSet, load_label_set  # noqa: E402

# How many disagreements the report lists by default.
EXAMPLES = 20
# The label set's projection whose tags are measured.
LAYOUT_LAYER = 'layout'
# The role a block whose text opens like a caption takes in the
# with_caption_text scores (ingestors/caption_text.py).
CAPTION_TEXT_ROLE = 'caption-text'


def _gather(store: Any, label_set: LabelSet,
            origin: str) -> Dict[str, Dict[str, Any]]:
    """Per ingest id, the labels of every layer and the review
    record, from ``origin`` in ``label_set``."""
    found: Dict[str, Dict[str, Any]] = {}
    for row in store.view('_all_docs', include_docs=True):
        doc = row.doc
        if (doc is None or doc['_id'].startswith('_design/')
                or doc.get('origin') != origin
                or doc.get('label_set') != label_set.version):
            continue
        entry = found.setdefault(doc['ingest_id'],
                                 {'labels': [], 'review': None})
        if doc.get('layer') == REVIEW_LAYER:
            entry['review'] = doc
        else:
            entry['labels'].extend(doc.get('labels') or [])
    return found


def _with_caption_text(table: Mapping[str, str]) -> Dict[str, str]:
    """``table`` plus the role caption text stands for."""
    return dict(table, **{CAPTION_TEXT_ROLE: CAPTION_TAG})


def report(store: Any, documents: Any, ingest: Any, *,
           label_set: LabelSet, origin: str,
           examples: int) -> Dict[str, Any]:
    """The agreement report.  ``store``, ``documents`` and ``ingest``
    (the label store, the structure store and the ingest database) are
    only read."""
    tags = list(label_set.projections[LAYOUT_LAYER].members)
    stale: List[str] = []
    missing: List[str] = []
    splits: collections.Counter = collections.Counter()
    by_route: DefaultDict[str, List[Comparison]] = (
        collections.defaultdict(list))
    by_split: DefaultDict[str, DefaultDict[str, List[Comparison]]] = (
        collections.defaultdict(lambda: collections.defaultdict(list)))
    without: DefaultDict[str, List[Comparison]] = (
        collections.defaultdict(list))
    mastheads: collections.Counter = collections.Counter()
    with_text: DefaultDict[str, List[Comparison]] = (
        collections.defaultdict(list))
    tables: Dict[str, Mapping[str, str]] = {}
    shown: List[Dict[str, Any]] = []
    gathered = _gather(store, label_set, origin)
    for ingest_id in sorted(gathered):
        entry = gathered[ingest_id]
        record = documents.get(ingest_id)
        document = (None if record is None
                    else load_document(documents, ingest_id))
        if record is None or document is None:
            missing.append(ingest_id)
            continue
        table = role_tags_for(document.provenance.engine)
        result = compare(document, entry['labels'], entry['review'], tags,
                         role_tags=table)
        if result.stale:
            stale.append(ingest_id)
            continue
        route = record.get('route') or '?'
        tables[route] = table
        first = first_page(document)
        kept = [label for label in entry['labels']
                if not is_masthead(document.blocks[label['block']], first)]
        mastheads[route] += len(entry['labels']) - len(kept)
        without[route].append(compare(document, kept, entry['review'],
                                      tags, role_tags=table))
        text_roles = [CAPTION_TEXT_ROLE if is_caption_text(block.text)
                      else engine_role(block) for block in document.blocks]
        with_text[route].append(compare(
            document, entry['labels'], entry['review'], tags,
            roles=text_roles, role_tags=_with_caption_text(table)))
        ingest_doc = ingest.get(ingest_id) or {}
        split = split_for(ingest_doc.get('doi')).value
        splits[split] += 1
        by_route[route].append(result)
        by_split[route][split].append(result)
        for disagreement in result.disagreements:
            if len(shown) >= examples:
                break
            shown.append(dict(disagreement, ingest_id=ingest_id,
                              route=route))
    return {
        'label_set': label_set.version,
        'origin': origin,
        'split_version': SPLIT_VERSION,
        'tags': tags,
        'documents': sum(splits.values()),
        'splits': dict(splits),
        'stale': stale,
        'missing': missing,
        'routes': {
            route: {
                'documents': len(results),
                'scores': scores(merge(results), tags, tables[route]),
                'by_split': {
                    split: scores(merge(part), tags, tables[route])
                    for split, part in sorted(by_split[route].items())},
                'masthead_blocks': mastheads[route],
                'without_masthead': scores(merge(without[route]), tags,
                                           tables[route]),
                'with_caption_text': scores(
                    merge(with_text[route]), tags,
                    _with_caption_text(tables[route])),
            }
            for route, results in sorted(by_route.items())},
        'examples': shown,
    }


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Report how OCR engine block roles agree with hand '
                    'layout labels (E6-2).')
    parser.add_argument('--label-store-db', default=LABEL_STORE_DB,
                        help=f'label store (default {LABEL_STORE_DB})')
    parser.add_argument('--documents-db', default=DOCUMENTS_DB,
                        help=f'structure store (default {DOCUMENTS_DB})')
    parser.add_argument('--label-set', default=HAND_V2,
                        help=f'label set version (default {HAND_V2})')
    parser.add_argument('--origin', default=HAND_V2,
                        help=f'label origin (default {HAND_V2})')
    parser.add_argument('--examples', type=int, default=EXAMPLES,
                        help='disagreements to list '
                             f'(default {EXAMPLES})')
    return parser


def main(argv: Optional[List[str]] = None, server: Any = None) -> int:
    """Print the report.  ``server`` (a couchdb.Server) is replaced in
    tests."""
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    if server is None:
        import couchdb

        server = couchdb.Server(config['couchdb_url'])
        server.resource.credentials = (config['couchdb_username'],
                                       config['couchdb_password'])
    result = report(server[args.label_store_db], server[args.documents_db],
                    server[config['ingest_db_name']],
                    label_set=load_label_set(args.label_set),
                    origin=args.origin, examples=args.examples)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
