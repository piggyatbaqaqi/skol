"""Tests for ingestors/fake_couchdb.py."""
from __future__ import annotations

import sys
from pathlib import Path

import couchdb
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.fake_couchdb import (  # noqa: E402
    FakeDatabase,
    FakeServer,
    attachment_digest,
)


def test_save_sets_id_and_rev_and_counts_writes() -> None:
    db = FakeDatabase('d')
    doc = {'_id': 'a', 'x': 1}
    db.save(doc)
    assert doc['_rev'] and db['a']['x'] == 1 and db.writes == 1
    assert 'a' in db and len(db) == 1 and list(db) == ['a']


def test_stale_rev_conflicts() -> None:
    db = FakeDatabase('d')
    doc = {'_id': 'a'}
    db.save(doc)
    stale = dict(doc)
    db.save(doc)
    with pytest.raises(couchdb.ResourceConflict):
        db.save(stale)
    with pytest.raises(couchdb.ResourceConflict):
        db.save({'_id': 'b', '_rev': '1-x'})


def test_missing_document() -> None:
    db = FakeDatabase('d')
    with pytest.raises(couchdb.ResourceNotFound):
        db['nope']
    assert db.get('nope', 'dflt') == 'dflt'


def test_attachments_round_trip_and_update_rev() -> None:
    db = FakeDatabase('d')
    doc = {'_id': 'a'}
    db.save(doc)
    rev = doc['_rev']
    db.put_attachment(doc, b'bytes', 'x.bin')
    db.put_attachment(doc, 'text', 'x.txt', 'text/plain')
    assert doc['_rev'] != rev
    blob = db.get_attachment('a', 'x.bin')
    assert blob is not None and blob.read() == b'bytes'
    text = db.get_attachment('a', 'x.txt')
    assert text is not None and text.read() == b'text'
    assert set(db['a']['_attachments']) == {'x.bin', 'x.txt'}
    assert db.get_attachment('a', 'absent') is None


def test_put_attachment_with_a_stale_rev_conflicts() -> None:
    db = FakeDatabase('d')
    doc = {'_id': 'a'}
    db.save(doc)
    stale = dict(doc)
    db.save(doc)
    with pytest.raises(couchdb.ResourceConflict):
        db.put_attachment(stale, b'x', 'x.bin')


def test_saving_without_stubs_drops_attachments() -> None:
    db = FakeDatabase('d')
    doc = {'_id': 'a'}
    db.save(doc)
    db.put_attachment(doc, b'x', 'keep.bin')
    db.put_attachment(doc, b'y', 'drop.bin')
    kept = db['a']
    del kept['_attachments']['drop.bin']
    db.save(kept)
    assert set(db['a']['_attachments']) == {'keep.bin'}
    assert db.get_attachment('a', 'drop.bin') is None
    bare = {'_id': 'a', '_rev': db['a']['_rev']}
    db.save(bare)
    assert '_attachments' not in db['a']
    assert db.get_attachment('a', 'keep.bin') is None


def test_all_docs_view() -> None:
    db = FakeDatabase('d')
    db.save({'_id': 'b', 'n': 2})
    db.save({'_id': 'a', 'n': 1})
    rows = db.view('_all_docs', include_docs=True)
    assert [(r.id, (r.doc or {})['n']) for r in rows] == [('a', 1), ('b', 2)]
    assert db.view('_all_docs')[0].doc is None
    with pytest.raises(NotImplementedError):
        db.view('other/view')


def test_server() -> None:
    server = FakeServer()
    db = server.create('x')
    assert 'x' in server and server['x'] is db
    with pytest.raises(couchdb.PreconditionFailed):
        server.create('x')
    with pytest.raises(couchdb.ResourceNotFound):
        server['y']


def test_attachment_digest_is_couchdbs() -> None:
    # CouchDB's digest of b'hello': md5, base64.
    assert attachment_digest(b'hello') == 'md5-XUFAKrxLKna5cZ2REBfFkg=='
    db = FakeDatabase('d')
    doc = {'_id': 'a'}
    db.save(doc)
    db.put_attachment(doc, b'hello', 'x.bin')
    assert db['a']['_attachments']['x.bin']['digest'] == (
        'md5-XUFAKrxLKna5cZ2REBfFkg==')
