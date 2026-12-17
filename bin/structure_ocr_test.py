"""Tests for bin/structure_ocr.py (E6-1a-4).

The ingest database is an in-memory fake holding PyMuPDF-built PDFs.
The engines are replaced by a fake runner that writes what Docling and
olmOCR write, so every step but the engine itself runs.
"""
from __future__ import annotations

import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pymupdf
import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import structure_ocr  # noqa: E402
from ingestors.docling_reader import DoclingReader  # noqa: E402
from ingestors.jats_reader import JatsReader  # noqa: E402
from ingestors.fake_couchdb import (  # noqa: E402
    FakeDatabase, FakeServer, attachment_digest)
from ingestors.structure_store import (  # noqa: E402
    DOCUMENTS_DB,
    Route,
    load_document,
    load_raw,
)
from ocr_bakeoff_manifest import Entry  # noqa: E402
from structure_ocr import (  # noqa: E402

    WORK_DIR,
    EngineRunner,
    SubprocessEngine,
    build_parser,
    classify_pass,
    docling_version,
    engine_pass,
    jats_pass,
    plan_batches,
    main,
    parse_shard,
    shard_of,
)


WHEN = '2026-12-11T00:00:00+00:00'
TEXT = ('Pileus convex, 3-5 cm broad, surface dry, '
        'brown at the disc and paler toward the margin.')


# ---------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------

def _pdf(kind: str) -> bytes:
    """A one-page PDF: ``digital`` (visible text), ``scan`` (a 300 ppi
    page image under invisible text) or ``blank``."""
    doc = pymupdf.open()
    page = doc.new_page(width=216, height=288)   # 3 x 4 inches
    if kind == 'scan':
        pixmap = pymupdf.Pixmap(pymupdf.csGRAY,
                                pymupdf.IRect(0, 0, 900, 1200), False)
        pixmap.clear_with(200)
        page.insert_image(page.rect, pixmap=pixmap)
        page.insert_text((10, 40), TEXT, fontsize=6, render_mode=3)
    elif kind == 'digital':
        page.insert_text((10, 40), TEXT, fontsize=6)
    data: bytes = doc.tobytes()
    doc.close()
    return data


TAXPUB_XML = b'''<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:tp="http://www.plazi.org/taxpub" dtd-version="3.0"
         xml:lang="en">
  <front><article-meta><title-group>
    <article-title>Two new species</article-title>
  </title-group></article-meta></front>
  <body><p><tp:taxon-name>Pileus</tp:taxon-name> convex.</p></body>
</article>
'''
JATS_XML = b'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE article PUBLIC
  "-//NLM//DTD JATS (Z39.96) Journal Publishing DTD v1.2 20190208//EN"
  "JATS-journalpublishing1.dtd">
<article dtd-version="1.2" xml:lang="en">
  <front><article-meta><title-group>
    <article-title>A plain article</article-title>
  </title-group></article-meta></front>
  <body><p>Stipe central.</p></body>
</article>
'''
# Detected as JATS from its header, but it does not parse.
BROKEN_JATS_XML = (b'<?xml version="1.0"?>\n<!DOCTYPE article PUBLIC '
                   b'"-//NLM//DTD JATS (Z39.96) Journal Publishing DTD '
                   b'v1.2 20190208//EN" "x.dtd">\n<article><body><p>cut')
DJVU_XML = b'<?xml version="1.0"?>\n<DjVuXML><BODY/></DjVuXML>\n'


def _add(db: FakeDatabase, doc_id: str, pdf: Optional[bytes],
         xml: Optional[bytes] = None, **fields: Any) -> None:
    doc: Dict[str, Any] = {'_id': doc_id, 'title': doc_id, **fields}
    db.save(doc)
    if pdf is not None:
        db.put_attachment(doc, pdf, 'article.pdf', 'application/pdf')
    if xml is not None:
        db.put_attachment(doc, xml, 'article.xml', 'application/xml')


def _ingest() -> FakeDatabase:
    db = FakeDatabase('skol_dev')
    _add(db, 'digital', _pdf('digital'))
    _add(db, 'scan', _pdf('scan'))
    _add(db, 'jats', _pdf('digital'), TAXPUB_XML, xml_format='taxpub')
    _add(db, 'blank', _pdf('blank'))
    _add(db, 'broken', b'<html>Not found</html>')
    _add(db, 'nopdf', None)
    db.save({'_id': '_design/skol', 'views': {}})
    return db


def _xml_ingest() -> FakeDatabase:
    """Documents with XML (E6-1b store integration)."""
    db = FakeDatabase('skol_dev')
    # TaxPub with its PDF.
    _add(db, 'taxpub', _pdf('digital'), TAXPUB_XML, xml_format='taxpub')
    # JATS and no PDF: today's classify pass gives these no record.
    _add(db, 'jatsonly', None, JATS_XML, xml_format='jats')
    # JATS with no xml_format: detected from the XML (decision 6).
    _add(db, 'undeclared', None, JATS_XML)
    # Declared JATS, but the XML does not parse.
    _add(db, 'brokenxml', None, BROKEN_JATS_XML, xml_format='jats')
    # Internet Archive DjVuXML is not JATS: the PDF decides.
    _add(db, 'djvu', _pdf('digital'), DJVU_XML, xml_format='djvu')
    # Declared TaxPub with no XML to read: the PDF decides.
    _add(db, 'declaredonly', _pdf('digital'), None, xml_format='taxpub')
    # XML in no format we know, and no PDF: nothing to read.
    _add(db, 'notxml', None, b'<html>Not found</html>')
    return db


def _digital_ingest(n: int) -> FakeDatabase:
    db = FakeDatabase('skol_dev')
    for i in range(n):
        _add(db, f'd{i}', _pdf('digital'))
    return db


# ---------------------------------------------------------------------
# A fake engine runner
# ---------------------------------------------------------------------

class FakeEngine:
    """Writes Docling's or olmOCR's output for each entry, except the
    stems in ``fail``; ``crash`` raises as a failed subprocess would."""

    def __init__(self, fail: Optional[Set[str]] = None,
                 crash: bool = False) -> None:
        self.fail = set(fail or ())
        self.crash = crash
        self.batches: List[List[str]] = []

    def __call__(self, route: Route, entries: List[Entry],
                 out_dir: Path) -> None:
        self.batches.append([e.stem for e in entries])
        for entry in entries:
            assert entry.pdf.is_file()
        if self.crash:
            raise subprocess.CalledProcessError(1, ['engine'])
        out_dir.mkdir(parents=True, exist_ok=True)
        live = [e for e in entries if e.stem not in self.fail]
        if route is Route.DOCLING:
            for entry in live:
                doc = DoclingDocument(name=entry.stem)
                doc.add_text(label=DocItemLabel.TEXT,
                             text=f'Text of {entry.stem}.')
                doc.save_as_json(out_dir / f'{entry.stem}.docling.json')
        else:
            results = out_dir / 'workspace' / 'results'
            results.mkdir(parents=True, exist_ok=True)
            lines = []
            for entry in live:
                text = f'Text of {entry.stem}.\n'
                lines.append(json.dumps({
                    'id': entry.stem, 'text': text, 'source': 'olmocr',
                    'metadata': {'Source-File': str(entry.pdf),
                                 'olmocr-version': '0.4.27',
                                 'pdf-total-pages': 1},
                    'attributes': {
                        'pdf_page_numbers': [[0, len(text), 1]],
                        'primary_language': ['en']}}))
            (results / 'output_fake.jsonl').write_text(
                ''.join(line + '\n' for line in lines))

    @property
    def stems(self) -> List[str]:
        return [s for batch in self.batches for s in batch]


def _classified(ingest: FakeDatabase) -> FakeDatabase:
    store = FakeDatabase(DOCUMENTS_DB)
    classify_pass(ingest, store, ingest_name='skol_dev', recorded_at=WHEN)
    return store


def _engine(ingest: FakeDatabase, store: FakeDatabase, route: Route,
            tmp_path: Path, engine: EngineRunner,
            **options: Any) -> 'collections.Counter[str]':
    args: Dict[str, Any] = dict(
        route=route, shard=(1, 1), recorded_at=WHEN,
        work_dir=tmp_path / 'work', run_engine=engine,
        engine_version='2.66.0' if route is Route.DOCLING else None)
    args.update(options)
    counts: 'collections.Counter[str]' = engine_pass(ingest, store, **args)
    return counts


def _text(store: FakeDatabase, doc_id: str) -> str:
    doc = load_document(store, doc_id)
    assert doc is not None
    return ' '.join(b.text for b in doc.blocks)


# ---------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------

@pytest.mark.parametrize('text, shard', [('1/4', (1, 4)), ('4/4', (4, 4)),
                                         ('1/1', (1, 1))])
def test_parse_shard(text: str, shard: Any) -> None:
    assert parse_shard(text) == shard


@pytest.mark.parametrize('text', ['0/4', '5/4', '1/0', '1', 'a/b', ''])
def test_parse_shard_refuses(text: str) -> None:
    with pytest.raises(ValueError):
        parse_shard(text)


def test_shard_rule() -> None:
    digest = int(hashlib.sha256(b'abc').hexdigest(), 16)
    assert shard_of('abc', 4) == digest % 4 + 1
    assert shard_of('abc', 1) == 1


def test_shards_partition_and_roughly_balance() -> None:
    ids = [f'doc-{i}' for i in range(400)]
    counts = collections.Counter(shard_of(i, 4) for i in ids)
    assert set(counts) == {1, 2, 3, 4}
    assert all(70 <= n <= 130 for n in counts.values())
    assert [shard_of(i, 4) for i in ids] == [shard_of(i, 4) for i in ids]


# ---------------------------------------------------------------------
# Classify pass
# ---------------------------------------------------------------------

def test_classify_records_a_route_per_pdf() -> None:
    ingest = _ingest()
    store = FakeDatabase(DOCUMENTS_DB)
    counts = classify_pass(ingest, store, ingest_name='skol_dev',
                           recorded_at=WHEN)
    assert {doc_id: store[doc_id]['route'] for doc_id in store} == {
        'digital': 'docling', 'scan': 'olmocr', 'jats': 'jats',
        'blank': 'empty', 'broken': 'error'}
    assert counts == collections.Counter(
        docling=1, olmocr=1, jats=1, empty=1, error=1)


def test_classify_records_evidence_and_digest() -> None:
    ingest = _ingest()
    store = _classified(ingest)
    scan = store['scan']
    assert (scan['pages'], scan['scanned_pages'], scan['min_ppi']) == (
        1, 1, 300)
    assert scan['pdf_digest'] == (
        ingest['scan']['_attachments']['article.pdf']['digest'])
    assert scan['ingest_db'] == 'skol_dev'
    assert 'PDF' in store['broken']['error']


def test_classify_records_an_unfetchable_pdf_as_an_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # CouchDB answers 404 for a zero-length attachment, so the PDF is
    # listed but can't be fetched (one such document in skol_dev,
    # 2026-12-14).  It is an error record, and the pass goes on.
    ingest = _ingest()
    fetch = ingest.get_attachment
    monkeypatch.setattr(
        ingest, 'get_attachment',
        lambda doc_id, name: None if doc_id == 'digital' else fetch(
            doc_id, name))
    store = FakeDatabase(DOCUMENTS_DB)
    counts = classify_pass(ingest, store, ingest_name='skol_dev',
                           recorded_at=WHEN)
    assert store['digital']['route'] == 'error'
    assert 'article.pdf' in store['digital']['error']
    assert store['scan']['route'] == 'olmocr'
    assert counts['error'] == 2   # this one and 'broken'


def test_classify_never_writes_the_ingest_database() -> None:
    ingest = _ingest()
    before = ingest.writes
    _classified(ingest)
    assert ingest.writes == before


def test_classify_again_skips_unchanged_documents() -> None:
    ingest = _ingest()
    store = _classified(ingest)
    writes = store.writes
    counts = classify_pass(ingest, store, ingest_name='skol_dev',
                           recorded_at=WHEN)
    assert counts == collections.Counter(skipped=5)
    assert store.writes == writes


def test_classify_redoes_a_changed_pdf() -> None:
    ingest = _ingest()
    store = _classified(ingest)
    doc = ingest['digital']
    ingest.put_attachment(doc, _pdf('scan'), 'article.pdf',
                          'application/pdf')
    classify_pass(ingest, store, ingest_name='skol_dev', recorded_at=WHEN)
    assert store['digital']['route'] == 'olmocr'


def test_classify_force_redoes_everything() -> None:
    ingest = _ingest()
    store = _classified(ingest)
    counts = classify_pass(ingest, store, ingest_name='skol_dev',
                           recorded_at=WHEN, force=True)
    assert sum(counts.values()) == 5 and 'skipped' not in counts


def test_classify_doc_ids_and_limit() -> None:
    ingest = _ingest()
    store = FakeDatabase(DOCUMENTS_DB)
    classify_pass(ingest, store, ingest_name='skol_dev', recorded_at=WHEN,
                  doc_ids=['scan', 'digital', 'nopdf'])
    assert set(store) == {'scan', 'digital'}
    store = FakeDatabase(DOCUMENTS_DB)
    classify_pass(ingest, store, ingest_name='skol_dev', recorded_at=WHEN,
                  limit=2)
    assert len(store) == 2


# ---------------------------------------------------------------------
# Engine pass
# ---------------------------------------------------------------------

def test_docling_pass(tmp_path: Path) -> None:
    ingest = _ingest()
    store = _classified(ingest)
    engine = FakeEngine()
    counts = _engine(ingest, store, Route.DOCLING, tmp_path, engine)
    assert counts == collections.Counter(read=1)
    assert engine.stems == ['digital']
    doc = load_document(store, 'digital')
    assert doc is not None
    assert _text(store, 'digital') == 'Text of digital.'
    assert (doc.provenance.engine, doc.provenance.engine_version) == (
        'docling', '2.66.0')
    assert store['digital']['provenance']['reader'] == 'docling_reader'
    raw = load_raw(store, 'digital')
    assert raw is not None and b'DoclingDocument' in raw
    # Other routes are left alone.
    assert load_document(store, 'scan') is None


def test_olmocr_pass(tmp_path: Path) -> None:
    ingest = _ingest()
    store = _classified(ingest)
    counts = _engine(ingest, store, Route.OLMOCR, tmp_path, FakeEngine())
    assert counts == collections.Counter(read=1)
    doc = load_document(store, 'scan')
    assert doc is not None
    assert _text(store, 'scan') == 'Text of scan.'
    # The scan's resolution comes from the classification.
    assert doc.provenance.min_ppi == 300
    assert doc.provenance.text_layer_discarded is True
    assert doc.provenance.engine_version == '0.4.27'


def test_engine_pass_never_writes_the_ingest_database(
        tmp_path: Path) -> None:
    ingest = _ingest()
    store = _classified(ingest)
    before = ingest.writes
    _engine(ingest, store, Route.DOCLING, tmp_path, FakeEngine())
    _engine(ingest, store, Route.OLMOCR, tmp_path, FakeEngine())
    assert ingest.writes == before
    assert 'article.txt' not in ingest['digital']['_attachments']


def test_shards_split_the_work(tmp_path: Path) -> None:
    ingest = _digital_ingest(12)
    store = _classified(ingest)
    seen = []
    for k in (1, 2, 3):
        engine = FakeEngine()
        _engine(ingest, store, Route.DOCLING, tmp_path, engine,
                shard=(k, 3))
        assert all(shard_of(s, 3) == k for s in engine.stems)
        seen += engine.stems
    assert sorted(seen) == sorted(f'd{i}' for i in range(12))


def test_batches_and_work_dir_cleanup(tmp_path: Path) -> None:
    ingest = _digital_ingest(5)
    store = _classified(ingest)
    engine = FakeEngine()
    _engine(ingest, store, Route.DOCLING, tmp_path, engine, batch_size=2)
    assert [len(b) for b in engine.batches] == [2, 2, 1]
    work = tmp_path / 'work'
    assert not work.exists() or not any(work.iterdir())


def test_missing_output_is_an_error_for_that_document(
        tmp_path: Path) -> None:
    ingest = _digital_ingest(3)
    store = _classified(ingest)
    counts = _engine(ingest, store, Route.DOCLING, tmp_path,
                     FakeEngine(fail={'d1'}))
    assert counts == collections.Counter(read=2, error=1)
    assert store['d1']['route'] == 'error'
    assert 'output' in store['d1']['error']
    assert load_document(store, 'd0') is not None


def test_a_crashed_batch_is_an_error_and_the_next_batch_runs(
        tmp_path: Path) -> None:
    ingest = _digital_ingest(3)
    store = _classified(ingest)
    calls = []

    def engine(route: Route, entries: List[Entry], out_dir: Path) -> None:
        calls.append(len(entries))
        FakeEngine(crash=len(calls) == 1)(route, entries, out_dir)

    counts = _engine(ingest, store, Route.DOCLING, tmp_path, engine,
                     batch_size=2)
    assert calls == [2, 1]
    assert counts == collections.Counter(error=2, read=1)


def test_errors_are_retried_by_the_docling_pass(tmp_path: Path) -> None:
    # An engine failure leaves route 'error'; the next pass of the same
    # route runs it again.
    ingest = _digital_ingest(1)
    store = _classified(ingest)
    _engine(ingest, store, Route.DOCLING, tmp_path, FakeEngine(fail={'d0'}))
    counts = _engine(ingest, store, Route.DOCLING, tmp_path, FakeEngine())
    assert counts == collections.Counter(read=1)
    assert store['d0']['route'] == 'docling'


def test_second_pass_skips(tmp_path: Path) -> None:
    ingest = _ingest()
    store = _classified(ingest)
    _engine(ingest, store, Route.DOCLING, tmp_path, FakeEngine())
    engine = FakeEngine()
    counts = _engine(ingest, store, Route.DOCLING, tmp_path, engine)
    assert engine.batches == []
    assert counts == collections.Counter(skipped=1)


def test_new_reader_version_rereads_without_the_engine(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ingest = _ingest()
    store = _classified(ingest)
    _engine(ingest, store, Route.DOCLING, tmp_path, FakeEngine())
    new_version = DoclingReader.version + '-next'
    monkeypatch.setattr(DoclingReader, 'version', new_version)
    engine = FakeEngine()
    counts = _engine(ingest, store, Route.DOCLING, tmp_path, engine)
    assert engine.batches == []
    assert counts == collections.Counter(reread=1)
    doc = load_document(store, 'digital')
    assert doc is not None and doc.provenance.reader_version == new_version


def test_docling_needs_its_version(tmp_path: Path) -> None:
    ingest = _ingest()
    store = _classified(ingest)
    engine = FakeEngine()
    with pytest.raises(ValueError, match='version'):
        _engine(ingest, store, Route.DOCLING, tmp_path, engine,
                engine_version=None)
    assert engine.batches == []


@pytest.mark.parametrize('route', [Route.JATS, Route.EMPTY, Route.ERROR])
def test_engine_pass_needs_an_engine_route(route: Route,
                                           tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=route.value):
        _engine(_ingest(), FakeDatabase(DOCUMENTS_DB), route, tmp_path,
                FakeEngine())


# ---------------------------------------------------------------------
# Docling's version
# ---------------------------------------------------------------------

def test_docling_version() -> None:
    calls = []

    def run(command: List[str], **kwargs: Any) -> Any:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout='2.66.0\n')

    assert docling_version(run) == '2.66.0'
    assert 'docling3.14' in calls[0]


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------

@pytest.mark.parametrize('argv', [
    [],                                         # no pass named
    ['--classify', '--route', 'docling'],       # two passes
    ['--route', 'docling', '--shard', '5/4'],
    ['--classify', '--bogus'],                  # strict parsing
])
def test_parser_refuses(argv: List[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_parser_defaults() -> None:
    args = build_parser().parse_args(['--route', 'docling'])
    assert args.shard == (1, 1)
    assert args.work_dir == WORK_DIR
    assert not str(WORK_DIR).startswith('/tmp')
    # None: each route's own default applies (BATCH_SIZES,
    # MEMORY_MAX_GIB), 2026-12-12.
    assert args.batch_size is None
    assert args.memory_max_gib is None


def test_main_classify_creates_the_documents_database() -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _ingest()
    assert main(['--classify', '--ingest-db-name', 'skol_dev'],
                server=server, now=WHEN) == 0
    assert server[DOCUMENTS_DB]['digital']['route'] == 'docling'


def test_main_docling_asks_docling_for_its_version(tmp_path: Path) -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _ingest()
    main(['--classify', '--ingest-db-name', 'skol_dev'], server=server,
         now=WHEN)

    def run(command: List[str], **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(command, 0, stdout='2.66.0\n')

    assert main(['--route', 'docling', '--ingest-db-name', 'skol_dev',
                 '--work-dir', str(tmp_path)],
                server=server, run_engine=FakeEngine(), run=run,
                now=WHEN) == 0
    doc = load_document(server[DOCUMENTS_DB], 'digital')
    assert doc is not None and doc.provenance.engine_version == '2.66.0'


# ---------------------------------------------------------------------
# The real engine runner (added with the implementation)
# ---------------------------------------------------------------------

class _Recorder:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, command: List[str], **kwargs: Any) -> Any:
        self.calls.append({'command': command, **kwargs})
        return subprocess.CompletedProcess(command, 0)


def _entries(tmp_path: Path, scan: bool) -> List[Entry]:
    pdf = tmp_path / 'd0.pdf'
    pdf.write_bytes(_pdf('scan' if scan else 'digital'))
    return [Entry(stem='d0', pdf=pdf, scan=scan, doc_id='d0')]


def test_subprocess_engine_runs_docling_on_the_gpu(tmp_path: Path) -> None:
    run = _Recorder()
    SubprocessEngine('cuda', 4.0, run=run)(
        Route.DOCLING, _entries(tmp_path, False), tmp_path / 'out')
    (call,) = run.calls
    command = call['command']
    assert 'ocr_bakeoff_docling.py' in ' '.join(command)
    assert command[command.index('--vram-limit-gib') + 1] == '4.0'
    assert call['check'] is True
    assert call['env'].get('CUDA_VISIBLE_DEVICES') != ''
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    assert manifest['documents'] == [{
        'stem': 'd0', 'pdf': str(tmp_path / 'd0.pdf'), 'scan': False,
        'doc_id': 'd0'}]
    assert (tmp_path / 'out' / 'tool.log').exists()


def test_subprocess_engine_can_hide_the_gpu_from_docling(
        tmp_path: Path) -> None:
    run = _Recorder()
    SubprocessEngine('cpu', run=run)(
        Route.DOCLING, _entries(tmp_path, False), tmp_path / 'out')
    assert run.calls[0]['env']['CUDA_VISIBLE_DEVICES'] == ''
    assert '--vram-limit-gib' not in run.calls[0]['command']


def test_subprocess_engine_runs_olmocr(tmp_path: Path) -> None:
    run = _Recorder()
    SubprocessEngine('cpu', 4.0, run=run)(
        Route.OLMOCR, _entries(tmp_path, True), tmp_path / 'out')
    command = run.calls[0]['command']
    assert command[command.index('-m') + 1] == 'olmocr.pipeline'
    assert str(tmp_path / 'out' / 'workspace') in command
    assert str(tmp_path / 'd0.pdf') in command


# ---------------------------------------------------------------------
# Batch size and memory cap per route (E6-1a-4, 2026-12-12)
#
# On 2026-12-12 an olmOCR run over a 50-scan batch grew vLLM to 37 GiB
# of host RAM; the kernel's OOM killer took it and the operator's
# editor with it.  olmOCR now runs smaller batches, and each engine run
# gets its own memory cap in a systemd scope, so a runaway process is
# killed at its own limit instead of starving the machine.
# ---------------------------------------------------------------------

def _scan_ingest(n: int) -> FakeDatabase:
    db = FakeDatabase('skol_dev')
    for i in range(n):
        _add(db, f's{i}', _pdf('scan'))
    return db


_BATCH_PAGES = pytest.mark.xfail(
    reason='--batch-pages and the 64 GiB olmOCR cap: not yet implemented',
    strict=True)


@_BATCH_PAGES
def test_route_defaults() -> None:
    assert structure_ocr.BATCH_SIZES == {Route.DOCLING: 50, Route.OLMOCR: 5}
    # olmOCR's host memory grows about 30 MiB a page over about 8 GiB
    # (18 Persoonia volumes, 2026-12-17): 64 GiB holds skol_dev's
    # largest olmOCR document (1,082 pages, about 41 GiB) whole, and a
    # 1,500-page batch keeps a run under the cap.
    assert structure_ocr.MEMORY_MAX_GIB == {Route.DOCLING: 8.0,
                                            Route.OLMOCR: 64.0}
    assert structure_ocr.BATCH_PAGES == {Route.DOCLING: None,
                                         Route.OLMOCR: 1500}


def test_main_olmocr_uses_its_own_batch_size(tmp_path: Path) -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _scan_ingest(7)
    main(['--classify', '--ingest-db-name', 'skol_dev'], server=server,
         now=WHEN)
    engine = FakeEngine()
    main(['--route', 'olmocr', '--ingest-db-name', 'skol_dev',
          '--work-dir', str(tmp_path)],
         server=server, run_engine=engine, now=WHEN)
    assert [len(b) for b in engine.batches] == [5, 2]


def test_main_batch_size_flag_overrides_the_route_default(
        tmp_path: Path) -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _scan_ingest(3)
    main(['--classify', '--ingest-db-name', 'skol_dev'], server=server,
         now=WHEN)
    engine = FakeEngine()
    main(['--route', 'olmocr', '--ingest-db-name', 'skol_dev',
          '--work-dir', str(tmp_path), '--batch-size', '2'],
         server=server, run_engine=engine, now=WHEN)
    assert [len(b) for b in engine.batches] == [2, 1]


# ---------------------------------------------------------------------
# --batch-pages: an engine run also stops at a page budget, since
# olmOCR's memory grows with the pages in the run, not the documents.
# ---------------------------------------------------------------------

@_BATCH_PAGES
@pytest.mark.parametrize('pages, size, budget, batches', [
    # No page budget: only the document count limits a run.
    ([3, 3, 3], 5, None, [[0, 1, 2]]),
    ([3, 3, 3], 2, None, [[0, 1], [2]]),
    # A run closes before the next document would pass the budget.
    ([100, 100, 100], 5, 250, [[0, 1], [2]]),
    # Exactly the budget fits.
    ([125, 125, 1], 5, 250, [[0, 1], [2]]),
    # The document count still applies under a page budget.
    ([10, 10, 10], 2, 250, [[0, 1], [2]]),
    # A document over the budget runs alone; it is not split or dropped.
    ([100, 300, 100], 5, 250, [[0], [1], [2]]),
    # Unknown page count: run alone rather than guess.
    ([None, 10, 10], 5, 250, [[0], [1, 2]]),
    # Queue order is kept; no reordering to pack runs fuller.
    ([200, 10, 200, 10], 5, 250, [[0, 1], [2, 3]]),
    ([], 5, 250, []),
])
def test_plan_batches(pages: List[Optional[int]], size: int,
                      budget: Optional[int],
                      batches: List[List[int]]) -> None:
    assert plan_batches(pages, size, budget) == batches


@_BATCH_PAGES
@pytest.mark.parametrize('size, budget', [(0, 250), (5, 0), (5, -1)])
def test_plan_batches_refuses_empty_limits(size: int, budget: int) -> None:
    with pytest.raises(ValueError):
        plan_batches([10], size, budget)


def _set_pages(store: FakeDatabase, pages: Dict[str, Optional[int]]) -> None:
    """Give classified records these page counts (classification
    records ``pages`` from the PDF; the fake PDFs are all one page)."""
    for doc_id, count in pages.items():
        record = store[doc_id]
        record['pages'] = count
        store.save(record)


@_BATCH_PAGES
def test_engine_pass_batches_by_pages(tmp_path: Path) -> None:
    ingest = _scan_ingest(4)
    store = _classified(ingest)
    _set_pages(store, {'s0': 600, 's1': 600, 's2': 600, 's3': 100})
    engine = FakeEngine()
    counts = _engine(ingest, store, Route.OLMOCR, tmp_path, engine,
                     batch_size=5, batch_pages=1500)
    assert engine.batches == [['s0', 's1'], ['s2', 's3']]
    assert counts['read'] == 4
    work = tmp_path / 'work'
    assert not work.exists() or not any(work.iterdir())


@_BATCH_PAGES
def test_engine_pass_runs_an_oversized_document_alone(
        tmp_path: Path) -> None:
    ingest = _scan_ingest(3)
    store = _classified(ingest)
    _set_pages(store, {'s0': 10, 's1': 1082, 's2': 10})
    engine = FakeEngine()
    counts = _engine(ingest, store, Route.OLMOCR, tmp_path, engine,
                     batch_size=5, batch_pages=1500)
    assert engine.batches == [['s0'], ['s1'], ['s2']]
    assert counts['read'] == 3


@_BATCH_PAGES
def test_engine_pass_without_a_page_budget_counts_documents(
        tmp_path: Path) -> None:
    ingest = _scan_ingest(3)
    store = _classified(ingest)
    _set_pages(store, {'s0': 1000, 's1': 1000, 's2': 1000})
    engine = FakeEngine()
    _engine(ingest, store, Route.OLMOCR, tmp_path, engine,
            batch_size=5, batch_pages=None)
    assert engine.batches == [['s0', 's1', 's2']]


def _olmocr_main(tmp_path: Path, pages: Dict[str, Optional[int]],
                 flags: List[str]) -> FakeEngine:
    server = FakeServer()
    server._dbs['skol_dev'] = _scan_ingest(len(pages))
    main(['--classify', '--ingest-db-name', 'skol_dev'], server=server,
         now=WHEN)
    _set_pages(server[DOCUMENTS_DB], pages)
    engine = FakeEngine()
    main(['--route', 'olmocr', '--ingest-db-name', 'skol_dev',
          '--work-dir', str(tmp_path), *flags],
         server=server, run_engine=engine, now=WHEN)
    return engine


@_BATCH_PAGES
def test_main_olmocr_uses_its_own_page_budget(tmp_path: Path) -> None:
    engine = _olmocr_main(tmp_path, {'s0': 1000, 's1': 1000}, [])
    assert engine.batches == [['s0'], ['s1']]


@_BATCH_PAGES
def test_main_olmocr_runs_a_1600_page_document_by_itself(
        tmp_path: Path) -> None:
    # Over olmOCR's 1,500-page default: alone, between small neighbours.
    engine = _olmocr_main(tmp_path, {'s0': 10, 's1': 1600, 's2': 10}, [])
    assert engine.batches == [['s0'], ['s1'], ['s2']]


@_BATCH_PAGES
def test_main_batch_pages_flag_overrides_the_route_default(
        tmp_path: Path) -> None:
    engine = _olmocr_main(tmp_path, {'s0': 1000, 's1': 1000},
                          ['--batch-pages', '2000'])
    assert engine.batches == [['s0', 's1']]


@_BATCH_PAGES
def test_main_batch_pages_zero_means_no_page_budget(tmp_path: Path) -> None:
    engine = _olmocr_main(tmp_path, {'s0': 1000, 's1': 1000},
                          ['--batch-pages', '0'])
    assert engine.batches == [['s0', 's1']]


@_BATCH_PAGES
def test_parser_batch_pages_default() -> None:
    # None: the route's own BATCH_PAGES applies.
    args = build_parser().parse_args(['--route', 'olmocr'])
    assert args.batch_pages is None


class _EngineFactory:
    """Stands in for SubprocessEngine in main(): records how it was
    built and runs a FakeEngine."""

    def __init__(self) -> None:
        self.made: List[Dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> FakeEngine:
        self.made.append(kwargs)
        return FakeEngine()


def _version(command: List[str], **kwargs: Any) -> Any:
    return subprocess.CompletedProcess(command, 0, stdout='2.66.0\n')


@pytest.mark.parametrize('route, flags, cap', [
    ('docling', [], 8.0),
    pytest.param('olmocr', [], 64.0, marks=_BATCH_PAGES),
    ('olmocr', ['--memory-max-gib', '12'], 12.0),
    ('olmocr', ['--memory-max-gib', '0'], None),     # no cap
])
def test_main_gives_the_engine_its_memory_cap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str,
        flags: List[str], cap: Optional[float]) -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _ingest()
    main(['--classify', '--ingest-db-name', 'skol_dev'], server=server,
         now=WHEN)
    factory = _EngineFactory()
    monkeypatch.setattr(structure_ocr, 'SubprocessEngine', factory)
    main(['--route', route, '--ingest-db-name', 'skol_dev',
          '--work-dir', str(tmp_path), *flags],
         server=server, run=_version, now=WHEN)
    (made,) = factory.made
    assert made['memory_max_gib'] == cap


def test_subprocess_engine_runs_in_a_capped_scope(tmp_path: Path) -> None:
    run = _Recorder()
    SubprocessEngine('cpu', 4.0, run=run, memory_max_gib=40.0)(
        Route.OLMOCR, _entries(tmp_path, True), tmp_path / 'out')
    command = run.calls[0]['command']
    scope = command[:command.index('--') + 1]
    assert scope == ['systemd-run', '--user', '--scope', '--quiet',
                     '-p', 'MemoryMax=40960M', '-p', 'MemorySwapMax=0',
                     '--']
    tool = command[len(scope):]
    assert tool[tool.index('-m') + 1] == 'olmocr.pipeline'


def test_subprocess_engine_cap_in_whole_mebibytes(tmp_path: Path) -> None:
    run = _Recorder()
    SubprocessEngine('cuda', 4.0, run=run, memory_max_gib=2.5)(
        Route.DOCLING, _entries(tmp_path, False), tmp_path / 'out')
    assert '-p' in run.calls[0]['command']
    assert 'MemoryMax=2560M' in run.calls[0]['command']


def test_subprocess_engine_without_a_cap_runs_the_tool_directly(
        tmp_path: Path) -> None:
    run = _Recorder()
    SubprocessEngine('cuda', 4.0, run=run)(
        Route.DOCLING, _entries(tmp_path, False), tmp_path / 'out')
    assert run.calls[0]['command'][0] != 'systemd-run'


# ---------------------------------------------------------------------
# JATS documents (E6-1b store integration, docs/plans/jats-reader.md §4)
# ---------------------------------------------------------------------

def _jats(ingest: FakeDatabase, store: FakeDatabase, tmp_path: Path,
          **options: Any) -> 'collections.Counter[str]':
    args: Dict[str, Any] = dict(shard=(1, 1), recorded_at=WHEN,
                                work_dir=tmp_path / 'work')
    args.update(options)
    counts: 'collections.Counter[str]' = jats_pass(ingest, store, **args)
    return counts


def _xml_digest(ingest: FakeDatabase, doc_id: str) -> str:
    digest: str = ingest[doc_id]['_attachments']['article.xml']['digest']
    return digest


def test_classify_routes_documents_with_xml() -> None:
    ingest = _xml_ingest()
    store = FakeDatabase(DOCUMENTS_DB)
    counts = classify_pass(ingest, store, ingest_name='skol_dev',
                           recorded_at=WHEN)
    assert {doc_id: store[doc_id]['route'] for doc_id in store} == {
        'taxpub': 'jats', 'jatsonly': 'jats', 'undeclared': 'jats',
        'brokenxml': 'jats', 'djvu': 'docling', 'declaredonly': 'docling'}
    assert counts == collections.Counter(jats=4, docling=2)


def test_classify_records_the_xml_digest_and_format() -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    taxpub = store['taxpub']
    assert (taxpub['xml_digest'], taxpub['xml_format']) == (
        _xml_digest(ingest, 'taxpub'), 'taxpub')
    assert taxpub['pdf_digest'] == (
        ingest['taxpub']['_attachments']['article.pdf']['digest'])
    assert store['jatsonly']['pdf_digest'] is None
    # Detected, and recorded, when the ingest document doesn't say.
    assert store['undeclared']['xml_format'] == 'jats'
    # An XML that isn't JATS is not recorded as the document's source.
    assert store['djvu']['xml_digest'] is None


def test_classify_again_skips_unchanged_xml_documents() -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    writes = store.writes
    counts = classify_pass(ingest, store, ingest_name='skol_dev',
                           recorded_at=WHEN)
    assert counts == collections.Counter(skipped=6)
    assert store.writes == writes


def test_classify_redoes_a_document_whose_xml_arrives() -> None:
    ingest = _digital_ingest(1)
    store = _classified(ingest)
    assert store['d0']['route'] == 'docling'
    doc = ingest['d0']
    doc['xml_format'] = 'taxpub'
    ingest.save(doc)
    ingest.put_attachment(doc, TAXPUB_XML, 'article.xml', 'application/xml')
    classify_pass(ingest, store, ingest_name='skol_dev', recorded_at=WHEN)
    assert store['d0']['route'] == 'jats'


def test_classify_never_writes_the_ingest_database_for_xml() -> None:
    ingest = _xml_ingest()
    before = ingest.writes
    _classified(ingest)
    assert ingest.writes == before


def test_jats_pass_reads_xml_into_the_store(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    counts = _jats(ingest, store, tmp_path)
    assert counts == collections.Counter(read=3, error=1)
    assert _text(store, 'taxpub') == 'Two new species Pileus convex.'
    assert _text(store, 'jatsonly') == 'A plain article Stipe central.'
    doc = load_document(store, 'undeclared')
    assert doc is not None
    assert (doc.provenance.reader, doc.provenance.reader_version) == (
        JatsReader.name, JatsReader.version)
    assert store['taxpub']['provenance']['engine'] == 'taxpub'
    # The model only: no copy of the XML (jats-reader.md §2.5).
    assert set(store['taxpub']['_attachments']) == {'document.json'}
    assert load_raw(store, 'taxpub') is None


def test_jats_pass_records_a_failure_and_keeps_its_xml_fields(
        tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    _jats(ingest, store, tmp_path)
    broken = store['brokenxml']
    assert broken['route'] == 'error'
    assert broken['error']
    assert (broken['xml_digest'], broken['xml_format']) == (
        _xml_digest(ingest, 'brokenxml'), 'jats')


def test_jats_pass_retries_a_failure_once_the_xml_is_fixed(
        tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    _jats(ingest, store, tmp_path)
    ingest.put_attachment(ingest['brokenxml'], JATS_XML, 'article.xml',
                          'application/xml')
    classify_pass(ingest, store, ingest_name='skol_dev', recorded_at=WHEN)
    counts = _jats(ingest, store, tmp_path)
    assert counts == collections.Counter(read=1, skipped=3)
    assert store['brokenxml']['route'] == 'jats'


def test_unfetchable_xml_is_an_error_not_a_crash(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As for a zero-length PDF: classify can't detect the format of an
    # undeclared XML it can't fetch, so it gets no record; the JATS pass
    # records an error for a declared one.
    ingest = _xml_ingest()
    fetch = ingest.get_attachment
    monkeypatch.setattr(
        ingest, 'get_attachment',
        lambda doc_id, name: None if doc_id in ('jatsonly', 'undeclared')
        and name == 'article.xml' else fetch(doc_id, name))
    store = _classified(ingest)
    assert 'undeclared' not in store
    counts = _jats(ingest, store, tmp_path)
    assert counts == collections.Counter(read=1, error=2)
    assert 'article.xml' in store['jatsonly']['error']


def test_jats_pass_skips_unchanged_documents(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    _jats(ingest, store, tmp_path)
    counts = _jats(ingest, store, tmp_path)
    # The broken XML is tried again; the rest are settled.
    assert counts == collections.Counter(skipped=3, error=1)


def test_jats_pass_reads_again_for_a_new_reader_version(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    _jats(ingest, store, tmp_path)
    monkeypatch.setattr(JatsReader, 'version', '99')
    counts = _jats(ingest, store, tmp_path, doc_ids=['taxpub'])
    assert counts == collections.Counter(read=1)
    assert store['taxpub']['provenance']['reader_version'] == '99'


def test_jats_pass_force_reads_everything(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    _jats(ingest, store, tmp_path)
    counts = _jats(ingest, store, tmp_path, force=True)
    assert counts == collections.Counter(read=3, error=1)


def test_jats_pass_doc_ids_limit_and_shards(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    assert _jats(ingest, store, tmp_path, doc_ids=['jatsonly']) == (
        collections.Counter(read=1))
    store = _classified(ingest)
    assert sum(_jats(ingest, store, tmp_path, limit=2).values()) == 2
    store = _classified(ingest)
    jats_ids = ['taxpub', 'jatsonly', 'undeclared', 'brokenxml']
    for k in (1, 2):
        _jats(ingest, store, tmp_path, shard=(k, 2))
        done = {i for i in jats_ids if store[i].get('provenance')
                or store[i]['route'] == 'error'}
        assert done == {i for i in jats_ids if shard_of(i, 2) <= k}


def test_jats_pass_touches_only_jats_documents(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    before = {i: store[i] for i in ('djvu', 'declaredonly')}
    _jats(ingest, store, tmp_path)
    assert {i: store[i] for i in ('djvu', 'declaredonly')} == before


def test_jats_pass_never_writes_the_ingest_database(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    before = ingest.writes
    _jats(ingest, store, tmp_path)
    assert ingest.writes == before


def test_jats_pass_leaves_no_scratch_files(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    _jats(ingest, store, tmp_path)
    work = tmp_path / 'work'
    assert not work.exists() or not any(work.iterdir())


def test_engine_passes_leave_jats_documents_alone(tmp_path: Path) -> None:
    ingest = _xml_ingest()
    store = _classified(ingest)
    engine = FakeEngine()
    _engine(ingest, store, Route.DOCLING, tmp_path, engine)
    assert sorted(engine.stems) == ['declaredonly', 'djvu']


def test_main_route_jats(tmp_path: Path,
                         capsys: pytest.CaptureFixture[str]) -> None:
    server = FakeServer()
    server._dbs['skol_dev'] = _xml_ingest()
    main(['--classify', '--ingest-db-name', 'skol_dev'], server=server,
         now=WHEN)
    capsys.readouterr()
    assert main(['--route', 'jats', '--ingest-db-name', 'skol_dev',
                 '--work-dir', str(tmp_path)], server=server,
                now=WHEN) == 0
    assert json.loads(capsys.readouterr().out) == {'error': 1, 'read': 3}
    assert load_document(server[DOCUMENTS_DB], 'jatsonly') is not None


def test_fake_digest_is_couchdbs() -> None:
    # The tests above compare stored digests with the fake's; this pins
    # the fake to CouchDB's md5 form.
    assert attachment_digest(b'') == 'md5-1B2M2Y8AsgTpgAmY7PhCfg=='
