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
from ingestors.fake_couchdb import FakeDatabase, FakeServer  # noqa: E402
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


def _add(db: FakeDatabase, doc_id: str, pdf: Optional[bytes],
         **fields: Any) -> None:
    doc: Dict[str, Any] = {'_id': doc_id, 'title': doc_id, **fields}
    db.save(doc)
    if pdf is not None:
        db.put_attachment(doc, pdf, 'article.pdf', 'application/pdf')


def _ingest() -> FakeDatabase:
    db = FakeDatabase('skol_dev')
    _add(db, 'digital', _pdf('digital'))
    _add(db, 'scan', _pdf('scan'))
    _add(db, 'jats', _pdf('digital'), xml_format='taxpub')
    _add(db, 'blank', _pdf('blank'))
    _add(db, 'broken', b'<html>Not found</html>')
    _add(db, 'nopdf', None)
    db.save({'_id': '_design/skol', 'views': {}})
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
    ['--route', 'jats'],                        # no engine
    ['--route', 'docling', '--shard', '5/4'],
    ['--classify', '--bogus'],                  # strict parsing
])
def test_parser_refuses(argv: List[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


@pytest.mark.xfail(strict=True, reason='E6-1a-4: per-route defaults')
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


@pytest.mark.xfail(strict=True, reason='E6-1a-4: per-route batch size')
def test_route_defaults() -> None:
    assert structure_ocr.BATCH_SIZES == {Route.DOCLING: 50, Route.OLMOCR: 5}
    assert structure_ocr.MEMORY_MAX_GIB == {Route.DOCLING: 8.0,
                                            Route.OLMOCR: 40.0}


@pytest.mark.xfail(strict=True, reason='E6-1a-4: per-route batch size')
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


@pytest.mark.xfail(strict=True, reason='E6-1a-4: memory cap')
@pytest.mark.parametrize('route, flags, cap', [
    ('docling', [], 8.0),
    ('olmocr', [], 40.0),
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


@pytest.mark.xfail(strict=True, reason='E6-1a-4: memory cap')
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


@pytest.mark.xfail(strict=True, reason='E6-1a-4: memory cap')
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
