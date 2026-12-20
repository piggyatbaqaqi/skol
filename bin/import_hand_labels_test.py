"""Tests for bin/import_hand_labels.py (E6-3b-3)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import import_hand_labels  # noqa: E402
from ingestors.document_model import (  # noqa: E402
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.fake_couchdb import FakeServer  # noqa: E402
from ingestors.structure_store import (  # noqa: E402
    DOCUMENTS_DB,
    Route,
    save_outcome,
)

NOW = '2026-12-18T00:00:00Z'
STORE = 'skol_label_store'
GOOD = ('[@Mycotaxon 118#Page-header*]\n'
        '[@Amanita nova sp. nov.#Nomenclature*]\n')
BLOCKS = ('Mycotaxon 118', 'Amanita nova sp. nov.')


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('DRY_RUN', 'HAND_DIR', 'VERBOSITY'):
        monkeypatch.delenv(name, raising=False)


def _document(doc_id: str) -> Document:
    return Document(
        doc_id=doc_id,
        blocks=tuple(Block(kind=BlockKind.PARAGRAPH, text=text,
                           source=SourceSpan(pages=(1,)))
                     for text in BLOCKS),
        provenance=Provenance(
            source_kind=SourceKind.BORN_DIGITAL, engine='docling',
            engine_version='0', reader='docling_reader',
            reader_version='3', recorded_at=NOW))


def _server(*training_ids: str, golden: tuple = (),
            no_document: tuple = (), no_dev_id: tuple = ()) -> FakeServer:
    """Training ids ``tN`` map to ingest ids ``devN``."""
    server = FakeServer()
    training = server.create('skol_training')
    v2 = server.create('skol_training_v2')
    store = server.create(DOCUMENTS_DB)
    for tid in training_ids:
        dev = 'dev' + tid[1:]
        training.save({'_id': tid} if tid in no_dev_id
                      else {'_id': tid, 'skol_dev_id': dev})
        v2.save({'_id': tid, 'is_golden': tid in golden})
        if tid not in no_document:
            save_outcome(store, dev, ingest_db='skol_dev',
                         pdf_digest='pdf-' + dev, route=Route.DOCLING,
                         recorded_at=NOW, document=_document(dev),
                         raw=b'{}')
    return server


def _hand_dir(tmp_path: Path, **files: str) -> Path:
    for tid, text in files.items():
        (tmp_path / tid).mkdir()
        (tmp_path / tid / 'article.txt.ann').write_text(text)
    return tmp_path


def _run(server: FakeServer, hand: Path, *extra: str,
         capsys: pytest.CaptureFixture[str]) -> tuple:
    code = import_hand_labels.main(['--hand-dir', str(hand), *extra],
                                   server=server, now=NOW)
    out, err = capsys.readouterr()
    return code, (json.loads(out) if out.strip() else None), err


def _records(server: FakeServer) -> List[Dict[str, Any]]:
    if STORE not in server:
        return []
    db = server[STORE]
    return [db[doc_id] for doc_id in sorted(db)]


def test_default_is_a_dry_run(tmp_path: Path,
                              capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1')
    code, report, _ = _run(server, _hand_dir(tmp_path, t1=GOOD),
                           capsys=capsys)
    assert code == 0
    assert report['dry_run'] is True
    assert report['imported'] == 1
    assert _records(server) == []


def test_write_stores_a_record_per_layer_and_review(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', 't2')
    code, report, _ = _run(server, _hand_dir(tmp_path, t1=GOOD, t2=GOOD),
                           '--write', capsys=capsys)
    assert code == 0
    assert report['files'] == 2 and report['imported'] == 2
    assert [r['_id'] for r in _records(server)] == [
        'dev1:hand-v2:hand-v2:layout', 'dev1:hand-v2:hand-v2:review',
        'dev1:hand-v2:hand-v2:treatment',
        'dev2:hand-v2:hand-v2:layout', 'dev2:hand-v2:hand-v2:review',
        'dev2:hand-v2:hand-v2:treatment']


def test_report_counts_block_outcomes(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, report, _ = _run(_server('t1'), _hand_dir(tmp_path, t1=GOOD),
                        capsys=capsys)
    assert report['blocks'] == {'labelled': 2}
    assert report['orphans'] == 0
    assert report['page_markers'] == 0


def test_source_digest_is_the_files_sha256(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1')
    _run(server, _hand_dir(tmp_path, t1=GOOD), '--write', capsys=capsys)
    digest = hashlib.sha256(GOOD.encode()).hexdigest()
    assert {r['source_digest'] for r in _records(server)} == {digest}
    assert {r['training_id'] for r in _records(server)} == {'t1'}


def test_golden_comes_from_the_golden_db(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', 't2', golden=('t2',))
    _run(server, _hand_dir(tmp_path, t1=GOOD, t2=GOOD), '--write',
         capsys=capsys)
    golden = {r['training_id']: r['golden'] for r in _records(server)}
    assert golden == {'t1': False, 't2': True}


def test_unknown_labels_stop_the_run_after_reading_every_file(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', 't2', 't3')
    hand = _hand_dir(tmp_path, t1='[@x#Holotype*]\n',
                     t2=GOOD, t3='a\n[@y#Comment*]\n')
    code, report, err = _run(server, hand, '--write', capsys=capsys)
    assert code == 1
    assert report is None
    assert 't1 line 1: Holotype' in err
    assert 't3 line 2: Comment' in err
    assert _records(server) == []


def test_a_document_not_yet_read_is_reported_and_left(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', 't2', no_document=('t2',))
    code, report, _ = _run(server, _hand_dir(tmp_path, t1=GOOD, t2=GOOD),
                           '--write', capsys=capsys)
    assert code == 0
    assert report['imported'] == 1
    assert report['missing'] == [
        {'training_id': 't2', 'reason': 'no structure record'}]


def test_a_failed_structure_record_counts_as_missing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', no_document=('t1',))
    save_outcome(server[DOCUMENTS_DB], 'dev1', ingest_db='skol_dev',
                 pdf_digest='pdf-dev1', route=Route.ERROR,
                 recorded_at=NOW, error='docling failed')
    _, report, _ = _run(server, _hand_dir(tmp_path, t1=GOOD),
                        capsys=capsys)
    assert report['missing'] == [
        {'training_id': 't1', 'reason': 'no document (route error)'}]


def test_a_training_id_without_an_ingest_id_is_missing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', no_dev_id=('t1',))
    _, report, _ = _run(server, _hand_dir(tmp_path, t1=GOOD, t9=GOOD),
                        capsys=capsys)
    assert report['missing'] == [
        {'training_id': 't1', 'reason': 'no skol_dev_id'},
        {'training_id': 't9', 'reason': 'not in skol_training'}]


def test_a_second_run_skips_what_is_imported(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1')
    hand = _hand_dir(tmp_path, t1=GOOD)
    _run(server, hand, '--write', capsys=capsys)
    writes = server[STORE].writes
    code, report, _ = _run(server, hand, '--write', capsys=capsys)
    assert code == 0
    assert report['imported'] == 0 and report['skipped'] == 1
    assert server[STORE].writes == writes


def test_a_changed_source_file_is_a_conflict_and_not_written(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1')
    hand = _hand_dir(tmp_path, t1=GOOD)
    _run(server, hand, '--write', capsys=capsys)
    before = _records(server)
    (hand / 't1' / 'article.txt.ann').write_text(
        GOOD.replace('Page-header', 'Misc-exposition'))
    code, report, _ = _run(server, hand, '--write', capsys=capsys)
    assert code == 1
    assert report['conflicts'] == ['t1']
    assert _records(server) == before


def test_hand_dir_comes_from_the_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv('HAND_DIR', str(_hand_dir(tmp_path, t1=GOOD)))
    code = import_hand_labels.main([], server=_server('t1'), now=NOW)
    assert code == 0
    assert json.loads(capsys.readouterr().out)['files'] == 1


def test_the_command_line_beats_the_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv('HAND_DIR', str(tmp_path / 'nowhere'))
    _, report, _ = _run(_server('t1'), _hand_dir(tmp_path, t1=GOOD),
                        capsys=capsys)
    assert report['files'] == 1


def test_the_parser_is_strict() -> None:
    with pytest.raises(SystemExit):
        import_hand_labels.build_parser().parse_args(['--hand-dri', 'x'])


def test_write_is_off_by_default() -> None:
    assert import_hand_labels.build_parser().parse_args([]).write is False


# --check-labels: the label check alone, in seconds, without CouchDB.

def test_check_labels_defaults_off() -> None:
    assert import_hand_labels.build_parser().parse_args([]).check_labels is (
        False)


def test_check_labels_reports_a_clean_set(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=GOOD, t2=GOOD)
    code, report, _ = _run(FakeServer(), hand, '--check-labels',
                           capsys=capsys)
    assert code == 0
    assert report == {'check_labels': True, 'label_set': 'hand-v2',
                      'files': 2, 'unknown': []}


def test_check_labels_lists_every_unknown_label(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1='[@x#Figure-exposition*]\n', t2=GOOD,
                     t3='a\n[@y#Figure-Caption*]\n')
    code, report, _ = _run(FakeServer(), hand, '--check-labels',
                           capsys=capsys)
    assert code == 1
    assert report['files'] == 3
    assert report['unknown'] == ['t1 line 1: Figure-exposition',
                                 't3 line 2: Figure-Caption']


def test_check_labels_never_touches_couchdb(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    def no_server(config: Dict[str, Any]) -> Any:
        raise AssertionError('--check-labels contacted CouchDB')

    monkeypatch.setattr(import_hand_labels, '_server', no_server)
    hand = _hand_dir(tmp_path, t1=GOOD)
    code = import_hand_labels.main(['--hand-dir', str(hand),
                                    '--check-labels'])
    capsys.readouterr()
    assert code == 0


def test_check_labels_and_write_contradict(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=GOOD)
    with pytest.raises(SystemExit):
        import_hand_labels.main(['--hand-dir', str(hand), '--check-labels',
                                 '--write'], server=FakeServer())
    assert '--check-labels and --write contradict' in capsys.readouterr().err


# --replace: corrected hand files overwrite what an older import wrote.

XFAIL_REPLACE = pytest.mark.xfail(strict=True,
                                  reason='--replace not implemented')
CORRECTED = GOOD.replace('Page-header', 'Misc-exposition')


def _labels(server: FakeServer) -> List[str]:
    return [label['label'] for record in _records(server)
            for label in record.get('labels') or []]


@XFAIL_REPLACE
def test_replace_writes_a_corrected_hand_file(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1')
    hand = _hand_dir(tmp_path, t1=GOOD)
    _run(server, hand, '--write', capsys=capsys)
    (hand / 't1' / 'article.txt.ann').write_text(CORRECTED)
    code, report, _ = _run(server, hand, '--write', '--replace',
                           capsys=capsys)
    assert code == 0
    assert (report['replaced'], report['conflicts']) == (1, [])
    assert 'Misc-exposition' in _labels(server)
    assert 'Page-header' not in _labels(server)
    digest = hashlib.sha256(CORRECTED.encode('utf-8')).hexdigest()
    assert {r['source_digest'] for r in _records(server)} == {digest}


@XFAIL_REPLACE
def test_replace_without_write_writes_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1')
    hand = _hand_dir(tmp_path, t1=GOOD)
    _run(server, hand, '--write', capsys=capsys)
    before = _records(server)
    (hand / 't1' / 'article.txt.ann').write_text(CORRECTED)
    code, report, _ = _run(server, hand, '--replace', capsys=capsys)
    assert code == 0
    assert report['replaced'] == 1
    assert _records(server) == before


@XFAIL_REPLACE
def test_replace_leaves_an_edited_document_as_a_conflict(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = _server('t1', 't2')
    hand = _hand_dir(tmp_path, t1=GOOD, t2=GOOD)
    _run(server, hand, '--write', capsys=capsys)
    store = server[STORE]
    for doc_id in sorted(store):
        if store[doc_id]['training_id'] == 't1':
            store.save(dict(store[doc_id], edited_at=NOW))
    edited = [r for r in _records(server) if r['training_id'] == 't1']
    for tid in ('t1', 't2'):
        (hand / tid / 'article.txt.ann').write_text(CORRECTED)
    code, report, _ = _run(server, hand, '--write', '--replace',
                           capsys=capsys)
    assert code == 1
    assert report['conflicts'] == ['t1']
    assert report['replaced'] == 1
    assert [r for r in _records(server)
            if r['training_id'] == 't1'] == edited


@XFAIL_REPLACE
def test_without_replace_the_report_counts_none_replaced(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, report, _ = _run(_server('t1'), _hand_dir(tmp_path, t1=GOOD),
                        capsys=capsys)
    assert report['replaced'] == 0


@XFAIL_REPLACE
def test_replace_and_check_labels_contradict(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hand = _hand_dir(tmp_path, t1=GOOD)
    with pytest.raises(SystemExit):
        import_hand_labels.main(['--hand-dir', str(hand), '--check-labels',
                                 '--replace'], server=FakeServer())
    assert '--check-labels and --replace contradict' in (
        capsys.readouterr().err)
