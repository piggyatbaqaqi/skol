#!/usr/bin/env python3
"""
Re-detect the XML format of ingest documents and set the fields that
describe it: ``xml_format``, ``is_jats``, ``is_taxpub`` and
``xml_available``.

New ingestions set these at ingest time (Pensoft, PMC; Internet Archive
not yet, Trello #502).  Run this against an ingest database to correct
documents ingested before, or ingested wrongly.

Every document with an ``article.xml`` attachment is considered, whether
or not it has an ``xml_format``:

  - **The source decides first.**  An Internet Archive ``xml_url``
    ending ``_djvu.xml`` is DjVuXML (the OCR text layer of a scan); the
    attachment is not fetched and the document is never weighed as JATS.
  - **Otherwise the content decides.**  The attachment's header is
    detected (``ingestors.xml_formats.detect``) and ``is_taxpub`` comes
    from ``is_taxpub_document``, which also reads the body for
    taxon-treatment markup.  The stored ``xml_format`` is not trusted:
    on 2026-12-04 production skol_dev held 1 062 TaxPub documents
    stored as ``jats``.
  - **Unrecognised content is left alone** and its id is reported.

Only fields that differ are written.  A second run changes nothing.

predict_classifier skips is_taxpub=True documents by default (use
--include-taxpub to override), and extract_treatments_to_couchdb reads
their article.xml directly, so documents this sets ``is_taxpub`` on move
from the ML path to the TaxPub-markup path.

Usage:
    python fixes/backfill_jats_flags.py --dry-run
    python fixes/backfill_jats_flags.py
    python fixes/backfill_jats_flags.py --database skol_dev
"""

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

from env_config import get_env_config  # noqa: E402
from ingestors.xml_formats import (  # noqa: E402
    detect,
    format_from_xml_url,
    is_jats_family,
    is_taxpub_document,
)

ARTICLE_XML = 'article.xml'


@dataclass
class BackfillCounts:
    """What one pass over a database did (or, dry, would do)."""

    updated: int = 0
    unchanged: int = 0
    no_xml: int = 0
    errors: int = 0
    unrecognised: List[str] = field(default_factory=list)


def _described_fields(doc: Dict[str, Any],
                      content: Optional[bytes]) -> Optional[Dict[str, Any]]:
    """All four format fields as they should be, or ``None`` when the
    format cannot be told."""
    fmt = format_from_xml_url(doc.get('xml_url'))
    if fmt is None:
        if content is None:
            return None
        fmt = detect(content)
        if fmt is None:
            return None
    else:
        content = None   # the source has decided; the body is not read
    return {
        'xml_format': fmt,
        'is_jats': is_jats_family(fmt),
        'is_taxpub': is_taxpub_document(fmt, content),
        'xml_available': True,
    }


def format_fields(doc: Dict[str, Any],
                  content: Optional[bytes]) -> Dict[str, Any]:
    """The fields to set on ``doc`` so that its ``xml_format``,
    ``is_jats``, ``is_taxpub`` and ``xml_available`` match its
    ``article.xml``.  A source URL that names the format (DjVuXML)
    decides without ``content``; otherwise the format is detected from
    ``content``.  Empty when the fields already match, or when the
    format cannot be told."""
    wanted = _described_fields(doc, content)
    if wanted is None:
        return {}
    return {k: v for k, v in wanted.items() if doc.get(k) != v}


def _read_article_xml(db: Any, doc_id: str) -> Optional[bytes]:
    attachment = db.get_attachment(doc_id, ARTICLE_XML)
    return None if attachment is None else bytes(attachment.read())


def backfill_db(db: Any, dry_run: bool = True,
                verbosity: int = 1) -> BackfillCounts:
    """Re-detect the format of every document with an ``article.xml``
    in ``db`` and set the fields :func:`format_fields` names."""
    counts = BackfillCounts()
    for doc_id in db:
        try:
            doc = db[doc_id]
        except Exception as exc:
            counts.errors += 1
            print(f"  ERROR fetching {doc_id}: {exc}", file=sys.stderr)
            continue

        if ARTICLE_XML not in (doc.get('_attachments') or {}):
            counts.no_xml += 1
            continue

        content: Optional[bytes] = None
        if format_from_xml_url(doc.get('xml_url')) is None:
            try:
                content = _read_article_xml(db, doc_id)
            except Exception as exc:
                counts.errors += 1
                print(f"  ERROR reading {doc_id}/{ARTICLE_XML}: {exc}",
                      file=sys.stderr)
                continue

        if _described_fields(doc, content) is None:
            counts.unrecognised.append(doc_id)
            continue

        changes = format_fields(doc, content)
        if not changes:
            counts.unchanged += 1
            continue

        if verbosity >= 2:
            action = "Would set" if dry_run else "Setting"
            print(f"  {action} {doc_id}: {changes}")
        if not dry_run:
            try:
                db.save({**doc, **changes})
            except Exception as exc:
                counts.errors += 1
                print(f"  ERROR saving {doc_id}: {exc}", file=sys.stderr)
                continue
        counts.updated += 1
    return counts


def backfill(database: str, dry_run: bool = True,
             verbosity: int = 1) -> BackfillCounts:
    """Connect to ``database`` and run :func:`backfill_db` on it."""
    import couchdb

    config = get_env_config()
    couchdb_url = f"http://{config['couchdb_host']}"
    server = couchdb.Server(couchdb_url)
    if config['couchdb_username'] and config['couchdb_password']:
        server.resource.credentials = (
            config['couchdb_username'],
            config['couchdb_password'],
        )

    if database not in server:
        print(f"Database not found: {database}", file=sys.stderr)
        sys.exit(1)

    counts = backfill_db(server[database], dry_run=dry_run,
                         verbosity=verbosity)
    if verbosity >= 1:
        action = "Would update" if dry_run else "Updated"
        print(
            f"{'DRY RUN: ' if dry_run else ''}"
            f"{action} {counts.updated} documents in '{database}'; "
            f"{counts.unchanged} already correct, "
            f"{counts.no_xml} without {ARTICLE_XML}, "
            f"{len(counts.unrecognised)} unrecognised, "
            f"{counts.errors} errors"
        )
        for doc_id in counts.unrecognised:
            print(f"  unrecognised format: {doc_id}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-detect the XML format of ingest documents and set "
                    "xml_format, is_jats, is_taxpub and xml_available."
    )
    parser.add_argument(
        '--database',
        default=None,
        help='CouchDB database (default: ingest_db_name from env config)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview changes without writing',
    )
    parser.add_argument(
        '-v', '--verbosity',
        type=int,
        default=1,
    )
    args = parser.parse_args()

    config = get_env_config()
    database = args.database or config.get('ingest_db_name', 'skol_dev')

    backfill(database=database, dry_run=args.dry_run, verbosity=args.verbosity)


if __name__ == '__main__':
    main()
