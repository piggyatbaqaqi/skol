"""Tests for bin/layout_agreement_report.py (E6-2 measure first)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import layout_agreement_report  # noqa: E402
from eval_split import SPLIT_VERSION, split_for  # noqa: E402
from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Document,
    Provenance,
    SourceKind,
    SourceSpan,
)
from ingestors.fake_couchdb import FakeServer  # noqa: E402
from ingestors.label_store import (  # noqa: E402
    LABEL_STORE_DB,
    text_digest,
)
from ingestors.structure_store import (  # noqa: E402
    DOCUMENTS_DB,
    Route,
    save_outcome,
)

NOW = '2026-12-19T00:00:00Z'
# (text, kind, Docling role or None, hand label)
DOCLING_BLOCKS: Tuple[Tuple[str, BlockKind, Optional[str], str], ...] = (
    ('Mycotaxon 118', BlockKind.PARAGRAPH, 'page_header', 'Page-header'),
    ('Persoonia 12', BlockKind.PARAGRAPH, None, 'Page-header'),
    ('Amanita nova', BlockKind.PARAGRAPH, None, 'Nomenclature'),
    ('Fig. 1. Spores', BlockKind.CAPTION, None, 'Figure-caption'),
)
OLMOCR_BLOCKS: Tuple[Tuple[str, BlockKind, Optional[str], str], ...] = (
    ('Amanita nova', BlockKind.PARAGRAPH, None, 'Nomenclature'),
    ('<table>1</table>', BlockKind.TABLE, None, 'Table'),
)
LAYOUT = {'Page-header', 'Figure-caption', 'Table', 'Key', 'Bibliography',
          'Index', 'ToC-entry'}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('INGEST_DB_NAME', 'VERBOSITY'):
        monkeypatch.delenv(name, raising=False)


def _block(text: str, kind: BlockKind, role: Optional[str]) -> Block:
    return Block(kind=kind, text=text, source=SourceSpan(pages=(1,)),
                 assertions=(() if role is None else (Assertion(
                     layer='layout', value=role, origin='ocr-layout'),)))


def _add(server: FakeServer, ingest_id: str, route: Route,
         blocks: Tuple[Tuple[str, BlockKind, Optional[str], str], ...], *,
         doi: Optional[str] = None, origin: str = 'hand-v2',
         label_set: str = 'hand-v2', stale: bool = False,
         orphans: Tuple[str, ...] = (), structure: bool = True,
         ingest: bool = True) -> None:
    """A structure record, label-store records and an ingest doc."""
    document = Document(
        doc_id=ingest_id,
        blocks=tuple(_block(t, k, r) for t, k, r, _ in blocks),
        provenance=Provenance(
            source_kind=SourceKind.BORN_DIGITAL, engine=route.value,
            engine_version='0', reader=f'{route.value}_reader',
            reader_version='2', recorded_at=NOW))
    if structure:
        save_outcome(server[DOCUMENTS_DB], ingest_id, ingest_db='skol_dev',
                     pdf_digest='pdf-' + ingest_id, route=route,
                     recorded_at=NOW, document=document, raw=b'{}')
    ingest_doc: Dict[str, Any] = {'_id': ingest_id, 'source': 'test'}
    if doi is not None:
        ingest_doc['doi'] = doi
    if ingest:
        server['skol_dev'].save(ingest_doc)
    layers: Dict[str, List[Dict[str, Any]]] = {'layout': [],
                                               'treatment': []}
    for index, (text, _kind, _role, label) in enumerate(blocks):
        digest = text_digest(text + ('!' if stale else ''))
        layers['layout' if label in LAYOUT else 'treatment'].append(
            {'block': index, 'text_digest': digest, 'label': label})
    common = {'origin': origin, 'label_set': label_set,
              'ingest_id': ingest_id}
    store = server[LABEL_STORE_DB]
    for layer, labels in layers.items():
        store.save(dict(common, layer=layer, labels=labels,
                        _id=f'{ingest_id}:{origin}:{label_set}:{layer}'))
    store.save(dict(common, layer='review', blocks=[],
                    orphans=[{'start': 0, 'end': 1, 'label': label,
                              'text': 'x'} for label in orphans],
                    page_markers=0,
                    _id=f'{ingest_id}:{origin}:{label_set}:review'))


def _server() -> FakeServer:
    server = FakeServer()
    for name in (DOCUMENTS_DB, LABEL_STORE_DB, 'skol_dev'):
        server.create(name)
    return server


def _run(server: FakeServer, *extra: str,
         capsys: pytest.CaptureFixture[str]) -> Tuple[int, Dict[str, Any]]:
    code = layout_agreement_report.main(list(extra), server=server)
    out, _ = capsys.readouterr()
    return code, json.loads(out)


def test_parser_is_strict() -> None:
    with pytest.raises(SystemExit):
        layout_agreement_report.build_parser().parse_args(['--exampels',
                                                           '3'])


def test_parser_defaults() -> None:
    args = layout_agreement_report.build_parser().parse_args([])
    assert args.label_store_db == 'skol_label_store'
    assert args.documents_db == DOCUMENTS_DB
    assert (args.label_set, args.origin) == ('hand-v2', 'hand-v2')
    assert args.examples == 20


def test_scores_each_route_separately(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS)
    _add(server, 'dev2', Route.OLMOCR, OLMOCR_BLOCKS,
         orphans=('Page-header', 'Page-header'))
    code, report = _run(server, capsys=capsys)
    assert code == 0
    assert report['documents'] == 2
    assert set(report['tags']) == LAYOUT
    docling = report['routes']['docling']['scores']
    assert docling['Page-header']['hand'] == 2
    assert docling['Page-header']['agreed'] == 1
    assert docling['Page-header']['missed_as'] == [['paragraph', 1]]
    assert docling['Figure-caption']['recall'] == pytest.approx(1.0)
    olmocr = report['routes']['olmocr']['scores']
    assert olmocr['Page-header']['dropped'] == 2
    assert olmocr['Page-header']['recall'] is None
    assert olmocr['Table']['agreed'] == 1
    assert report['routes']['olmocr']['documents'] == 1


def test_splits_by_the_ingest_documents_doi(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    # The first DOI of this form that lands outside training.
    doi = next(f'10.3897/mycokeys.1.{n}' for n in range(1000)
               if split_for(f'10.3897/mycokeys.1.{n}').value != 'train')
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS, doi=doi)
    _add(server, 'dev2', Route.DOCLING, DOCLING_BLOCKS)
    _, report = _run(server, capsys=capsys)
    assert report['split_version'] == SPLIT_VERSION
    split = split_for(doi).value
    expected = {split: 1, 'train': 1}
    assert report['splits'] == expected
    by_split = report['routes']['docling']['by_split']
    assert by_split[split]['Page-header']['hand'] == 2
    assert set(by_split) == set(expected)


def test_a_document_missing_from_the_ingest_db_is_training(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS, ingest=False)
    _, report = _run(server, capsys=capsys)
    assert report['splits'] == {'train': 1}


def test_stale_documents_are_listed_and_not_counted(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS)
    _add(server, 'dev2', Route.DOCLING, DOCLING_BLOCKS, stale=True)
    _, report = _run(server, capsys=capsys)
    assert report['stale'] == ['dev2']
    assert report['documents'] == 1
    assert report['routes']['docling']['scores']['Page-header'][
        'hand'] == 2


def test_documents_without_a_structure_record_are_missing(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS)
    _add(server, 'dev2', Route.DOCLING, DOCLING_BLOCKS, structure=False)
    _, report = _run(server, capsys=capsys)
    assert report['missing'] == ['dev2']
    assert report['documents'] == 1


def test_other_origins_and_label_sets_are_ignored(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS)
    _add(server, 'dev2', Route.DOCLING, DOCLING_BLOCKS, origin='claude')
    _add(server, 'dev3', Route.DOCLING, DOCLING_BLOCKS,
         label_set='hand-v3')
    _, report = _run(server, capsys=capsys)
    assert report['documents'] == 1
    _, report = _run(server, '--origin', 'claude', capsys=capsys)
    assert report['documents'] == 1
    assert report['origin'] == 'claude'


def test_examples_are_capped_and_name_their_document(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    for n in range(1, 4):
        _add(server, f'dev{n}', Route.DOCLING, DOCLING_BLOCKS)
    _, report = _run(server, '--examples', '2', capsys=capsys)
    assert len(report['examples']) == 2
    first = report['examples'][0]
    assert (first['ingest_id'], first['route'], first['block']) == (
        'dev1', 'docling', 1)
    assert (first['hand'], first['role']) == ('Page-header', 'paragraph')


def test_the_report_writes_nothing(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, DOCLING_BLOCKS)
    before = {name: {doc_id: copy.deepcopy(server[name][doc_id])
                     for doc_id in server[name]}
              for name in (DOCUMENTS_DB, LABEL_STORE_DB, 'skol_dev')}
    _run(server, capsys=capsys)
    after = {name: {doc_id: server[name][doc_id] for doc_id in server[name]}
             for name in before}
    assert after == before


# E6-2a: a role table per engine, and Page-header without masthead lines.


def test_each_route_is_scored_with_its_engines_role_table(
        capsys: pytest.CaptureFixture[str]) -> None:
    """olmOCR's table has no caption role, so its CAPTION blocks predict
    nothing."""
    server = _server()
    _add(server, 'dev1', Route.OLMOCR, (
        ('Fig. 1. Spores', BlockKind.CAPTION, None, 'Figure-caption'),
        ('<table>1</table>', BlockKind.TABLE, None, 'Table'),
    ))
    _, report = _run(server, capsys=capsys)
    olmocr = report['routes']['olmocr']['scores']
    assert olmocr['Figure-caption']['predicted'] == 0
    assert olmocr['Figure-caption']['missed_as'] == [['caption', 1]]
    assert olmocr['Table']['agreed'] == 1


def test_document_index_predicts_no_toc_entry(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, (
        ('1a. Spores small ..... 2', BlockKind.PARAGRAPH,
         'document_index', 'Key'),
    ))
    _, report = _run(server, capsys=capsys)
    assert report['routes']['docling']['scores']['ToC-entry'][
        'predicted'] == 0


MASTHEAD_BLOCKS: Tuple[Tuple[str, BlockKind, Optional[str], str], ...] = (
    ('ISSN (print) 0093-4666', BlockKind.PARAGRAPH, 'page_header',
     'Misc-exposition'),
    ('Mycotaxon 118', BlockKind.PARAGRAPH, 'page_header', 'Page-header'),
    ('Amanita nova', BlockKind.PARAGRAPH, None, 'Nomenclature'),
)


def test_page_header_is_scored_with_and_without_masthead_lines(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.DOCLING, MASTHEAD_BLOCKS)
    _, report = _run(server, capsys=capsys)
    docling = report['routes']['docling']
    assert docling['masthead_blocks'] == 1
    assert docling['scores']['Page-header']['precision'] == (
        pytest.approx(0.5))
    without = docling['without_masthead']
    assert without['Page-header']['precision'] == pytest.approx(1.0)
    assert without['Page-header']['hand'] == 1
    assert without['Page-header']['predicted'] == 1


# E6-2c: captions recognised by their text, on top of the engine roles.

XFAIL_2C = pytest.mark.xfail(strict=True, reason='E6-2c not implemented')

CAPTION_BLOCKS: Tuple[Tuple[str, BlockKind, Optional[str], str], ...] = (
    ('Fig. 1. Spores.', BlockKind.PARAGRAPH, None, 'Figure-caption'),
    ('Fig. 3 shows the spores.', BlockKind.PARAGRAPH, None,
     'Misc-exposition'),
    ('Amanita nova', BlockKind.PARAGRAPH, None, 'Nomenclature'),
)


@XFAIL_2C
def test_caption_text_is_scored_on_top_of_the_engine_roles(
        capsys: pytest.CaptureFixture[str]) -> None:
    server = _server()
    _add(server, 'dev1', Route.OLMOCR, CAPTION_BLOCKS)
    _, report = _run(server, capsys=capsys)
    olmocr = report['routes']['olmocr']
    assert olmocr['scores']['Figure-caption']['predicted'] == 0
    with_text = olmocr['with_caption_text']['Figure-caption']
    assert (with_text['predicted'], with_text['agreed']) == (1, 1)
    assert with_text['precision'] == pytest.approx(1.0)
    assert with_text['recall'] == pytest.approx(1.0)


@XFAIL_2C
def test_engine_captions_still_count_with_caption_text(
        capsys: pytest.CaptureFixture[str]) -> None:
    """A Docling caption whose text doesn't open like one stays a
    prediction: caption text adds to the engine roles."""
    server = _server()
    _add(server, 'dev1', Route.DOCLING, (
        ('Basidia, x 1000.', BlockKind.CAPTION, None, 'Figure-caption'),
        ('Fig. 2. Asci.', BlockKind.PARAGRAPH, None, 'Figure-caption'),
    ))
    _, report = _run(server, capsys=capsys)
    docling = report['routes']['docling']
    assert docling['scores']['Figure-caption']['agreed'] == 1
    assert docling['with_caption_text']['Figure-caption']['agreed'] == 2


@XFAIL_2C
def test_caption_text_overrides_another_engine_tag(
        capsys: pytest.CaptureFixture[str]) -> None:
    """A caption Docling called a page header counts as a caption."""
    server = _server()
    _add(server, 'dev1', Route.DOCLING, (
        ('Fig. 1. Spores.', BlockKind.PARAGRAPH, 'page_header',
         'Figure-caption'),
    ))
    _, report = _run(server, capsys=capsys)
    with_text = report['routes']['docling']['with_caption_text']
    assert with_text['Figure-caption']['agreed'] == 1
    assert with_text['Page-header']['predicted'] == 0
