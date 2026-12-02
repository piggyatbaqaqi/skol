"""Tests for bin/ocr_bakeoff_fetch.py.

No CouchDB is reached: ``Couch`` is tested against a fake ``urlopen``,
and everything else against ``FakeCouch``, a dict of documents.
"""

import base64
import io
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ocr_bakeoff_fetch import (  # noqa: E402
    HEADER_BYTES, Couch, build_parser, draw_taxpub, fetch_document, main,
    slug, stem_for, taxpub_candidates, write_manifest)
from ocr_bakeoff_manifest import load_manifest  # noqa: E402

TAXPUB_XML = (b'<?xml version="1.0"?>\n<!DOCTYPE article PUBLIC '
              b'"-//TaxonX//DTD Taxonomic Treatment Publishing DTD v0 '
              b'20100105//EN" "tax-treatment-NS0.dtd">\n<article '
              b'xmlns:tp="http://www.plazi.org/taxpub"><front/></article>')
JATS_XML = (b'<?xml version="1.0"?>\n<!DOCTYPE article PUBLIC "-//NLM//DTD '
            b'JATS (Z39.96) Journal Archiving and Interchange DTD v1.2 '
            b'20190208//EN" "JATS-archivearticle1.dtd">\n<article/>')
DJVU_XML = b'<?xml version="1.0"?>\n<!DOCTYPE DjVuXML>\n<DjVuXML/>'


class FakeResponse(io.BytesIO):
    def __enter__(self) -> 'FakeResponse':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class FakeUrlopen:
    """Records each Request; replies with the next canned body."""

    def __init__(self, *bodies: bytes) -> None:
        self.bodies = list(bodies)
        self.requests: List[Any] = []

    def __call__(self, request: Any, timeout: Optional[float] = None
                 ) -> FakeResponse:
        self.requests.append(request)
        return FakeResponse(self.bodies.pop(0))


class FakeCouch(Couch):
    """Documents as {id: {'fields': {...}, 'attachments': {name: bytes}}}."""

    def __init__(self, docs: Dict[str, Dict[str, Any]]) -> None:
        self.docs = docs
        self.posts: List[Any] = []
        self.reads: List[Any] = []

    def get_json(self, path: str) -> Any:
        db, doc_id = path.strip('/').split('/', 1)
        doc = self.docs[doc_id]
        return {'_id': doc_id, **doc['fields'],
                '_attachments': {n: {'length': len(b)}
                                 for n, b in doc['attachments'].items()}}

    def post_json(self, path: str, body: Any) -> Any:
        self.posts.append((path, body))
        wanted = [k.replace('_attachments.', '').replace('\\.', '.')
                  for k in body['selector']]
        return {'docs': [{'_id': i} for i, d in self.docs.items()
                         if all(w in d['attachments'] for w in wanted)]}

    def attachment(self, db: str, doc_id: str, name: str,
                   max_bytes: Optional[int] = None) -> bytes:
        self.reads.append((doc_id, name, max_bytes))
        data: bytes = self.docs[doc_id]['attachments'][name]
        return data if max_bytes is None else data[:max_bytes]


def doc(xml: Optional[bytes] = None, text: bool = True, pdf: bool = True,
        **fields: Any) -> Dict[str, Any]:
    attachments: Dict[str, bytes] = {}
    if pdf:
        attachments['article.pdf'] = b'%PDF-1.4 ' + fields.get(
            'journal', 'x').encode()
    if xml is not None:
        attachments['article.xml'] = xml
    if text:
        attachments['article.txt'] = b'baseline text'
    return {'fields': fields, 'attachments': attachments}


def corpus() -> Dict[str, Dict[str, Any]]:
    return {
        'aaaa0001': doc(TAXPUB_XML, journal='MycoKeys', volume='37',
                        year=2018),
        'aaaa0002': doc(TAXPUB_XML, journal='MycoKeys', volume='40',
                        year=2018),
        'aaaa0003': doc(JATS_XML, journal='Mycologia', year=2001),
        'aaaa0004': doc(TAXPUB_XML, journal='Persoonia', year=2019),
        'aaaa0005': doc(TAXPUB_XML, text=False, journal='MycoKeys'),
        'bbbb0001': doc(DJVU_XML, journal='Sydowia', volume='22'),
        'cccc0001': doc(None, journal='Mycotaxon', volume='6'),
    }


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestCouch:
    def test_get_json_sends_basic_auth(self) -> None:
        opener = FakeUrlopen(b'{"db_name": "skol_dev"}')
        couch = Couch('http://localhost:5984/', 'u', 'p', urlopen=opener)
        assert couch.get_json('/skol_dev') == {'db_name': 'skol_dev'}
        (request,) = opener.requests
        assert request.full_url == 'http://localhost:5984/skol_dev'
        assert request.get_header('Authorization') == (
            'Basic ' + base64.b64encode(b'u:p').decode())

    def test_post_json(self) -> None:
        opener = FakeUrlopen(b'{"docs": []}')
        couch = Couch('http://h:5984', 'u', 'p', urlopen=opener)
        assert couch.post_json('/db/_find', {'selector': {}}) == {
            'docs': []}
        (request,) = opener.requests
        assert request.get_method() == 'POST'
        assert json.loads(request.data) == {'selector': {}}
        assert request.get_header('Content-type') == 'application/json'

    def test_attachment_escapes_and_limits(self) -> None:
        opener = FakeUrlopen(b'0123456789')
        couch = Couch('http://h:5984', 'u', 'p', urlopen=opener)
        assert couch.attachment('skol_dev', 'a/b c', 'article.xml',
                                max_bytes=4) == b'0123'
        (request,) = opener.requests
        assert request.full_url == (
            'http://h:5984/skol_dev/a%2Fb%20c/article.xml')

    def test_attachment_whole(self) -> None:
        couch = Couch('http://h:5984', 'u', 'p',
                      urlopen=FakeUrlopen(b'x' * 5000))
        assert len(couch.attachment('db', 'd', 'article.pdf')) == 5000


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestDraw:
    def test_candidates_need_pdf_xml_and_text(self) -> None:
        couch = FakeCouch(corpus())
        assert taxpub_candidates(couch, 'skol_dev') == [
            'aaaa0001', 'aaaa0002', 'aaaa0003', 'aaaa0004', 'bbbb0001']
        ((path, body),) = couch.posts
        assert path == '/skol_dev/_find'
        assert body['fields'] == ['_id']
        assert set(body['selector']) == {
            '_attachments.article\\.pdf', '_attachments.article\\.xml',
            '_attachments.article\\.txt'}

    def test_keeps_only_taxpub_in_seeded_order(self) -> None:
        couch = FakeCouch(corpus())
        candidates = taxpub_candidates(couch, 'skol_dev')
        shuffled = list(candidates)
        random.Random(7).shuffle(shuffled)
        expected = [i for i in shuffled
                    if i in ('aaaa0001', 'aaaa0002', 'aaaa0004')][:2]
        assert draw_taxpub(couch, 'skol_dev', candidates, 2, 7) == expected
        # Only headers are read.
        assert {r[2] for r in couch.reads} == {HEADER_BYTES}

    def test_same_seed_same_draw(self) -> None:
        couch = FakeCouch(corpus())
        candidates = taxpub_candidates(couch, 'skol_dev')
        assert (draw_taxpub(couch, 'skol_dev', candidates, 3, 1)
                == draw_taxpub(couch, 'skol_dev', candidates, 3, 1))

    def test_not_enough_taxpub(self) -> None:
        couch = FakeCouch(corpus())
        candidates = taxpub_candidates(couch, 'skol_dev')
        with pytest.raises(ValueError):
            draw_taxpub(couch, 'skol_dev', candidates, 4, 1)

    def test_detect_is_replaceable(self) -> None:
        couch = FakeCouch(corpus())
        assert draw_taxpub(couch, 'skol_dev', ['aaaa0003'], 1, 0,
                           detect=lambda header: 'taxpub') == ['aaaa0003']


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestStems:
    def test_slug(self) -> None:
        assert slug('Contr. Univ. Mich. Herb.') == 'contrunivmichherb'
        assert slug('22(5-6)') == '2256'

    def test_full(self) -> None:
        assert stem_for({'_id': 'aaaa0001ffff', 'journal': 'MycoKeys',
                         'volume': '37', 'year': 2018}, 'taxpub') == (
            'taxpub_mycokeys_v37_2018_aaaa0001')

    def test_sparse(self) -> None:
        assert stem_for({'_id': 'cccc0001ffff', 'journal': 'Mycotaxon',
                         'volume': '6'}, 'scan') == 'scan_mycotaxon_v6_cccc0001'
        assert stem_for({'_id': 'dddd0001'}, 'scan') == 'scan_doc_dddd0001'


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestFetchDocument:
    def test_taxpub_gets_pdf_xml_and_text(self, tmp_path: Path) -> None:
        couch = FakeCouch(corpus())
        entry = fetch_document(couch, 'skol_dev', 'aaaa0001', tmp_path,
                               scan=False)
        stem = 'taxpub_mycokeys_v37_2018_aaaa0001'
        assert entry == {'stem': stem, 'doc_id': 'aaaa0001',
                         'pdf': f'pdfs/{stem}.pdf', 'xml': f'pdfs/{stem}.xml',
                         'text': f'baseline/{stem}.txt', 'scan': False}
        assert (tmp_path / entry['pdf']).read_bytes().startswith(b'%PDF')
        assert (tmp_path / entry['xml']).read_bytes() == TAXPUB_XML
        assert (tmp_path / entry['text']).read_text() == 'baseline text'

    def test_scan_never_gets_xml(self, tmp_path: Path) -> None:
        couch = FakeCouch(corpus())
        entry = fetch_document(couch, 'skol_dev', 'bbbb0001', tmp_path,
                               scan=True)
        assert entry['stem'] == 'scan_sydowia_v22_bbbb0001'
        assert entry['scan'] is True
        assert 'xml' not in entry
        assert not list(tmp_path.rglob('*.xml'))
        assert (tmp_path / entry['text']).is_file()

    def test_non_taxpub_xml_is_not_written(self, tmp_path: Path) -> None:
        entry = fetch_document(FakeCouch(corpus()), 'skol_dev', 'aaaa0003',
                               tmp_path, scan=False)
        assert 'xml' not in entry

    def test_no_text(self, tmp_path: Path) -> None:
        entry = fetch_document(FakeCouch(corpus()), 'skol_dev', 'aaaa0005',
                               tmp_path, scan=False)
        assert 'text' not in entry

    def test_no_pdf(self, tmp_path: Path) -> None:
        docs = {'eeee0001': doc(TAXPUB_XML, pdf=False, journal='J')}
        with pytest.raises(ValueError):
            fetch_document(FakeCouch(docs), 'skol_dev', 'eeee0001',
                           tmp_path, scan=False)


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestWriteManifest:
    def test_loads_back(self, tmp_path: Path) -> None:
        couch = FakeCouch(corpus())
        entries = [fetch_document(couch, 'skol_dev', 'aaaa0001', tmp_path,
                                  scan=False),
                   fetch_document(couch, 'skol_dev', 'cccc0001', tmp_path,
                                  scan=True)]
        path = write_manifest(tmp_path, entries)
        assert path == tmp_path / 'manifest.json'
        assert json.loads(path.read_text())['version'] == 1
        loaded = load_manifest(path)
        assert [e.stem for e in loaded] == [e['stem'] for e in entries]
        assert loaded[0].xml == tmp_path / entries[0]['xml']
        assert loaded[1].scan is True and loaded[1].xml is None
        assert loaded[0].doc_id == 'aaaa0001'


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestCli:
    def test_parser(self) -> None:
        args = build_parser().parse_args([
            '--out-dir', 'o', '--taxpub', '5', '--seed', '3',
            '--scan', 'a', 'b', '--ingest-url', 'http://localhost:5984'])
        assert args.out_dir == Path('o')
        assert (args.taxpub, args.seed, args.scan) == (5, 3, ['a', 'b'])
        assert args.ingest_url == 'http://localhost:5984'
        defaults = build_parser().parse_args(['--out-dir', 'o'])
        assert (defaults.taxpub, defaults.seed, defaults.scan) == (
            0, None, [])

    def test_parser_is_strict(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(['--out-dir', 'o', '--nope'])

    def test_main_writes_set_and_record(self, tmp_path: Path) -> None:
        out = tmp_path / 'smoke'
        assert main(['--out-dir', str(out), '--taxpub', '2', '--seed', '7',
                     '--scan', 'bbbb0001', 'cccc0001'],
                    couch=FakeCouch(corpus())) == 0
        entries = load_manifest(out / 'manifest.json')
        assert [e.scan for e in entries] == [False, False, True, True]
        assert all(e.xml is not None for e in entries[:2])
        record = json.loads((out / 'fetch.json').read_text())
        assert record['seed'] == 7
        assert record['database'] == 'skol_dev'
        assert record['candidates'] == 5
        assert record['taxpub'] == [e.doc_id for e in entries[:2]]
        assert record['scan'] == ['bbbb0001', 'cccc0001']
        assert 'fetched_at' in record
        assert 'password' not in json.dumps(record).lower()

    def test_main_records_a_chosen_seed(self, tmp_path: Path) -> None:
        out = tmp_path / 'smoke'
        assert main(['--out-dir', str(out), '--taxpub', '1'],
                    couch=FakeCouch(corpus())) == 0
        assert isinstance(json.loads(
            (out / 'fetch.json').read_text())['seed'], int)

    def test_main_never_overwrites_a_manifest(self, tmp_path: Path) -> None:
        (tmp_path / 'manifest.json').write_text('{"keep": 1}')
        assert main(['--out-dir', str(tmp_path), '--scan', 'cccc0001'],
                    couch=FakeCouch(corpus())) == 1
        assert json.loads((tmp_path / 'manifest.json').read_text()) == {
            'keep': 1}

    def test_main_needs_something_to_fetch(self, tmp_path: Path) -> None:
        assert main(['--out-dir', str(tmp_path)],
                    couch=FakeCouch(corpus())) == 1
