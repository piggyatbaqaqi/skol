#!/usr/bin/env python3
"""
Structure OCR over an ingest database: classify each PDF, then run
Docling or olmOCR and store the document model (Trello 8Es69klb,
E6-1a-4).  Design: docs/plans/structure-ocr-runs.md.

Two passes:

* ``--classify`` records each document's route in
  ``skol_exp_experiment6_00_00_documents`` (``ingestors/structure_store.py``):
  ``jats`` for a JATS-family ``article.xml``, with or without a PDF (the
  PDF is not read), otherwise ``docling``, ``olmocr``, ``empty`` or
  ``error`` from ``ingestors/pdf_kind.py``.
* ``--route docling|olmocr [--shard K/N]`` runs the engine over that
  route's documents in shard K of N (``sha256(doc_id) mod N``), in
  batches of ``--batch-size`` documents and ``--batch-pages`` pages
  (``plan_batches``), reads each output with the route's reader
  and stores the model and the raw output.
* ``--route jats [--shard K/N]`` reads each JATS document's
  ``article.xml`` with the JATS reader and stores the model only
  (docs/plans/jats-reader.md §4).

The ingest database is only read.  Re-runs skip unchanged documents and
re-read stored output for a new reader version
(``structure_store.plan``; ``plan_jats`` for JATS); ``--force`` reruns.
A document whose PDF or XML changed after classification is left for
the next ``--classify``.

Docling runs with the GPU (``--docling-device cuda``, held to
``--vram-limit-gib`` each) or without it (``cpu``, beside olmOCR).

Usage::

    structure_ocr.py --classify
    parallel -j 4 structure_ocr.py --route docling --shard {}/4 ::: 1 2 3 4
    structure_ocr.py --route olmocr
    structure_ocr.py --route jats
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple)

# Allow running as a script: the repo root (ingestors) and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from env_config import common_parser, get_env_config  # noqa: E402
from ingestors.docling_reader import DoclingReader  # noqa: E402
from ingestors.document_model import Document  # noqa: E402
from ingestors.document_reader import ReadContext  # noqa: E402
from ingestors.jats_reader import JatsReader  # noqa: E402
from ingestors.olmocr_reader import OlmocrReader, find_record  # noqa: E402
from ingestors.pdf_kind import classify_pdf  # noqa: E402
from ingestors.structure_store import (  # noqa: E402
    DOCUMENTS_DB,
    Action,
    Route,
    kind_of,
    load_raw,
    plan,
    plan_jats,
    route_for,
    save_outcome,
)
from ingestors.xml_formats import detect, is_jats_family  # noqa: E402
from ocr_bakeoff_manifest import VERSION, Entry  # noqa: E402
from ocr_bakeoff_run import (  # noqa: E402
    DOCLING_ENV, tool_command, tool_env)

WORK_DIR = Path('/data/skol/structure-ocr')
PDF = 'article.pdf'
XML = 'article.xml'
ENGINE_ROUTES = (Route.DOCLING, Route.OLMOCR)
# Documents per engine run.  olmOCR's are small: a 50-scan batch grew
# vLLM to 37 GiB of host RAM on 2026-12-12.
BATCH_SIZES: Dict[Route, int] = {Route.DOCLING: 50, Route.OLMOCR: 5}
# Host-memory cap per engine run (a systemd scope's MemoryMax).  Docling
# peaked at about 4.4 GiB a process on 2026-12-12.  olmOCR grows about
# 30 MiB a page over about 8 GiB (18 Persoonia volumes, 2026-12-17):
# 64 GiB holds skol_dev's largest olmOCR document (1,082 pages) whole.
MEMORY_MAX_GIB: Dict[Route, float] = {Route.DOCLING: 8.0,
                                      Route.OLMOCR: 64.0}
# Pages per engine run, besides BATCH_SIZES (Trello 64BSSYB9).  None:
# no page budget.  1,500 olmOCR pages stay under the 64 GiB cap.
BATCH_PAGES: Dict[Route, Optional[int]] = {Route.DOCLING: None,
                                           Route.OLMOCR: 1500}

# Runs one engine over a batch: (route, entries, output directory).
# Docling writes ``<out>/<stem>.docling.json``; olmOCR writes its results
# JSONL under ``<out>/workspace/results/``.
EngineRunner = Callable[[Route, List[Entry], Path], None]


def parse_shard(text: str) -> Tuple[int, int]:
    """``K/N`` as ``(K, N)``, 1 <= K <= N.

    Raises:
        ValueError: Otherwise.
    """
    parts = text.split('/')
    if len(parts) != 2:
        raise ValueError(f'shard must be K/N, got {text!r}')
    shard, shards = int(parts[0]), int(parts[1])
    if not 1 <= shard <= shards:
        raise ValueError(f'shard must have 1 <= K <= N, got {text!r}')
    return shard, shards


def shard_of(doc_id: str, shards: int) -> int:
    """The 1-based shard of ``doc_id``: ``sha256(doc_id) mod shards``
    plus one."""
    digest = hashlib.sha256(doc_id.encode('utf-8')).hexdigest()
    return int(digest, 16) % shards + 1


def docling_version(run: Callable[..., Any] = subprocess.run) -> str:
    """The Docling version installed in the Docling conda env."""
    result = run(
        ['conda', 'run', '-n', DOCLING_ENV, '--no-capture-output', 'python',
         '-c', 'import importlib.metadata as m; print(m.version("docling"))'],
        capture_output=True, text=True, check=True)
    version: str = result.stdout.strip()
    return version


def _digest(doc: Mapping[str, Any], name: str) -> Optional[str]:
    meta = (doc.get('_attachments') or {}).get(name)
    return meta.get('digest') if meta else None


def _pdf_digest(doc: Mapping[str, Any]) -> Optional[str]:
    return _digest(doc, PDF)


def _fetch(ingest: Any, doc_id: str, name: str) -> bytes:
    """The content of attachment ``name``.

    Raises:
        ValueError: When it can't be fetched.  CouchDB answers 404 for
            a zero-length attachment its document still lists.
    """
    blob = ingest.get_attachment(doc_id, name)
    if blob is None:
        raise ValueError(f'{doc_id}: {name} is listed but could not be '
                         'fetched (zero-length?)')
    data: bytes = blob.read()
    return data


def _jats_xml(ingest: Any,
              doc: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """``(digest, format)`` of the document's ``article.xml`` when it is
    in a JATS-family format; ``(None, None)`` otherwise.

    The declared ``xml_format`` is trusted; the XML is read only when
    none is declared, and an undeclared XML that can't be fetched is
    taken to be in no known format.
    """
    digest = _digest(doc, XML)
    if digest is None:
        return None, None
    xml_format = doc.get('xml_format')
    if not xml_format:
        try:
            xml_format = detect(_fetch(ingest, doc['_id'], XML))
        except ValueError:
            return None, None
    if not is_jats_family(xml_format):
        return None, None
    return digest, xml_format


def _ingest_docs(ingest: Any, doc_ids: Optional[Sequence[str]],
                 limit: Optional[int]) -> Iterator[Dict[str, Any]]:
    """Ingest documents with an ``article.pdf`` or an ``article.xml``,
    in id order."""
    if doc_ids:
        docs = (ingest.get(doc_id) for doc_id in doc_ids)
    else:
        docs = (row.doc for row in ingest.view('_all_docs',
                                               include_docs=True))
    taken = 0
    for doc in docs:
        if doc is None or doc['_id'].startswith('_design/'):
            continue
        if _pdf_digest(doc) is None and _digest(doc, XML) is None:
            continue
        if limit is not None and taken >= limit:
            return
        taken += 1
        yield doc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def classify_pass(ingest: Any, store: Any, *, ingest_name: str,
                  recorded_at: str,
                  doc_ids: Optional[Sequence[str]] = None,
                  limit: Optional[int] = None,
                  force: bool = False) -> collections.Counter:
    """Record the route of each ingest document with an ``article.pdf``
    or a JATS-family ``article.xml``.  XML in any other format, with no
    PDF, gets no record.

    Returns counts by route, plus ``skipped`` for documents whose PDF
    and JATS XML are both unchanged.
    """
    counts: collections.Counter = collections.Counter()
    for doc in _ingest_docs(ingest, doc_ids, limit):
        doc_id = doc['_id']
        digest = _pdf_digest(doc)
        xml_digest, xml_format = _jats_xml(ingest, doc)
        if digest is None and xml_digest is None:
            continue
        record = store.get(doc_id)
        if (not force and record is not None
                and record.get('pdf_digest') == digest
                and record.get('xml_digest') == xml_digest):
            counts['skipped'] += 1
            continue
        common: Dict[str, Any] = dict(
            ingest_db=ingest_name, pdf_digest=digest,
            recorded_at=recorded_at)
        if xml_digest is not None:
            save_outcome(store, doc_id, route=Route.JATS,
                         xml_digest=xml_digest, xml_format=xml_format,
                         **common)
            counts[Route.JATS.value] += 1
            continue
        try:
            kind = classify_pdf(_fetch(ingest, doc_id, PDF))
        except ValueError as error:
            save_outcome(store, doc_id, route=Route.ERROR, error=str(error),
                         **common)
            counts[Route.ERROR.value] += 1
            continue
        route = route_for(kind)
        save_outcome(store, doc_id, route=route, kind=kind, **common)
        counts[route.value] += 1
    return counts


def _engine_records(store: Any, route: Route, shard: Tuple[int, int],
                    doc_ids: Optional[Sequence[str]],
                    limit: Optional[int]) -> List[Dict[str, Any]]:
    """The records ``route``'s engine owns in ``shard``: its route, or
    an error on a document classified for it."""
    wanted = set(doc_ids) if doc_ids else None
    records: List[Dict[str, Any]] = []
    for row in store.view('_all_docs', include_docs=True):
        record = row.doc
        if record is None or record['_id'].startswith('_design/'):
            continue
        if wanted is not None and record['_id'] not in wanted:
            continue
        if shard_of(record['_id'], shard[1]) != shard[0]:
            continue
        owner = record.get('route')
        if owner == Route.ERROR.value:
            kind = kind_of(record)
            owner = route_for(kind).value if kind is not None else None
        if owner != route.value:
            continue
        records.append(record)
        if limit is not None and len(records) >= limit:
            break
    return records


def _read(route: Route, reader: Any, out_dir: Path, entry: Entry,
          context: ReadContext) -> Tuple[Document, bytes]:
    """Read one document's output; ``(document, raw output)``.

    Raises:
        ValueError: When the engine wrote no output for it.
    """
    if route is Route.DOCLING:
        path = out_dir / f'{entry.stem}.docling.json'
        if not path.is_file():
            raise ValueError(f'Docling wrote no output for {entry.stem}')
        return reader.read(path, context), path.read_bytes()
    combined = out_dir / 'results.jsonl'
    if not combined.exists():
        results = sorted((out_dir / 'workspace' / 'results').glob('*.jsonl'))
        combined.write_text(''.join(r.read_text(encoding='utf-8')
                                    for r in results), encoding='utf-8')
    try:
        record = find_record(combined, entry.pdf)
    except ValueError as error:
        raise ValueError(
            f'olmOCR wrote no output for {entry.stem}: {error}') from error
    return reader.read(combined, context), json.dumps(record).encode()


def plan_batches(pages: Sequence[Optional[int]], batch_size: int,
                 batch_pages: Optional[int]) -> List[List[int]]:
    """Group the queue (each document's page count, in queue order)
    into engine runs: indices, in order.

    A run holds at most ``batch_size`` documents and, with a
    ``batch_pages`` budget, closes before the next document would pass
    it.  A document over the budget, or with no page count, runs alone.

    Raises:
        ValueError: For a batch size or page budget below 1.
    """
    if batch_size < 1:
        raise ValueError(f'batch size {batch_size}: need at least 1')
    if batch_pages is not None and batch_pages < 1:
        raise ValueError(f'page budget {batch_pages}: need at least 1')
    batches: List[List[int]] = []
    current: List[int] = []
    total = 0
    for index, count in enumerate(pages):
        alone = batch_pages is not None and (
            count is None or count > batch_pages)
        full = len(current) >= batch_size or (
            batch_pages is not None and count is not None
            and total + count > batch_pages)
        if current and (alone or full):
            batches.append(current)
            current, total = [], 0
        current.append(index)
        total += count or 0
        if alone:
            batches.append(current)
            current, total = [], 0
    if current:
        batches.append(current)
    return batches


def engine_pass(ingest: Any, store: Any, *, route: Route,
                shard: Tuple[int, int], recorded_at: str, work_dir: Path,
                run_engine: EngineRunner,
                engine_version: Optional[str] = None,
                batch_size: Optional[int] = None,
                batch_pages: Optional[int] = None,
                doc_ids: Optional[Sequence[str]] = None,
                limit: Optional[int] = None,
                force: bool = False) -> collections.Counter:
    """Run ``route``'s engine over its documents in ``shard`` and store
    the results, ``batch_size`` documents per engine run (default
    ``BATCH_SIZES[route]``) and at most ``batch_pages`` pages (None: no
    page budget; see ``plan_batches``).

    Returns counts of ``read``, ``reread``, ``skipped`` and ``error``,
    and ``stale`` for documents whose PDF changed since classification
    (``--classify`` again first).

    Raises:
        ValueError: For a route without an engine, or Docling without
            ``engine_version``.
    """
    if route not in ENGINE_ROUTES:
        raise ValueError(f'route {route.value} runs no engine')
    if route is Route.DOCLING and not engine_version:
        raise ValueError('a Docling run needs engine_version: Docling\'s '
                         'output does not record it')
    reader: Any = DoclingReader() if route is Route.DOCLING else OlmocrReader()
    if batch_size is None:
        batch_size = BATCH_SIZES[route]
    counts: collections.Counter = collections.Counter()
    ingest_name = getattr(ingest, 'name', '')
    tag = f'{route.value}-{shard[0]}of{shard[1]}'

    def context(doc_id: str, pdf: Path,
                record: Mapping[str, Any]) -> ReadContext:
        kind = kind_of(record)
        return ReadContext(
            doc_id=doc_id, source_pdf=pdf, recorded_at=recorded_at,
            engine_version=engine_version,
            min_ppi=(kind.min_ppi if route is Route.OLMOCR and kind
                     else None))

    def save(doc_id: str, digest: str, **outcome: Any) -> None:
        save_outcome(store, doc_id, ingest_db=ingest_name, pdf_digest=digest,
                     recorded_at=recorded_at, **outcome)

    queue: List[Tuple[Dict[str, Any], str]] = []
    for record in _engine_records(store, route, shard, doc_ids, limit):
        doc_id = record['_id']
        doc = ingest.get(doc_id)
        digest = _pdf_digest(doc) if doc is not None else None
        if digest is None or digest != record.get('pdf_digest'):
            counts['stale'] += 1
            continue
        action = plan(record, digest, reader.name, reader.version, force)
        if action is Action.SKIP:
            counts['skipped'] += 1
        elif action is Action.REREAD:
            raw = load_raw(store, doc_id)
            assert raw is not None   # plan saw the attachment
            scratch = work_dir / f'{tag}-reread'
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                path = scratch / ('raw.json' if route is Route.DOCLING
                                  else 'raw.jsonl')
                path.write_bytes(raw if route is Route.DOCLING
                                 else raw + b'\n')
                document = reader.read(
                    path, context(doc_id, Path(f'{doc_id}.pdf'), record))
            finally:
                shutil.rmtree(scratch)
            save(doc_id, digest, route=route, document=document, raw=raw)
            counts['reread'] += 1
        else:
            queue.append((record, digest))

    runs = plan_batches([record.get('pages') for record, _digest in queue],
                        batch_size, batch_pages)
    for number, indices in enumerate(runs, 1):
        batch = [queue[i] for i in indices]
        batch_dir = work_dir / f'{tag}-batch{number}'
        pdf_dir, out_dir = batch_dir / 'pdfs', batch_dir / 'out'
        pdf_dir.mkdir(parents=True, exist_ok=True)
        try:
            entries = []
            for record, _digest in batch:
                pdf = pdf_dir / f'{record["_id"]}.pdf'
                pdf.write_bytes(
                    ingest.get_attachment(record['_id'], PDF).read())
                entries.append(Entry(stem=record['_id'], pdf=pdf,
                                     scan=route is Route.OLMOCR,
                                     doc_id=record['_id']))
            try:
                run_engine(route, entries, out_dir)
                crashed: Optional[str] = None
            except (subprocess.CalledProcessError, OSError) as error:
                crashed = f'{route.value} failed: {error}'
            for (record, digest), entry in zip(batch, entries):
                doc_id = record['_id']
                if crashed is not None:
                    save(doc_id, digest, route=Route.ERROR, error=crashed)
                    counts['error'] += 1
                    continue
                try:
                    document, raw = _read(route, reader, out_dir, entry,
                                          context(doc_id, entry.pdf, record))
                except ValueError as error:
                    save(doc_id, digest, route=Route.ERROR, error=str(error))
                    counts['error'] += 1
                    continue
                save(doc_id, digest, route=route, document=document, raw=raw)
                counts['read'] += 1
        finally:
            shutil.rmtree(batch_dir, ignore_errors=True)
    return counts


def _jats_records(store: Any, shard: Tuple[int, int],
                  doc_ids: Optional[Sequence[str]],
                  limit: Optional[int]) -> List[Dict[str, Any]]:
    """The records the JATS pass owns in ``shard``: those with JATS XML,
    whether read, waiting or failed."""
    wanted = set(doc_ids) if doc_ids else None
    records: List[Dict[str, Any]] = []
    for row in store.view('_all_docs', include_docs=True):
        record = row.doc
        if record is None or record['_id'].startswith('_design/'):
            continue
        if wanted is not None and record['_id'] not in wanted:
            continue
        if shard_of(record['_id'], shard[1]) != shard[0]:
            continue
        if record.get('xml_digest') is None or record.get('route') not in (
                Route.JATS.value, Route.ERROR.value):
            continue
        records.append(record)
        if limit is not None and len(records) >= limit:
            break
    return records


def jats_pass(ingest: Any, store: Any, *, shard: Tuple[int, int],
              recorded_at: str, work_dir: Path,
              doc_ids: Optional[Sequence[str]] = None,
              limit: Optional[int] = None,
              force: bool = False) -> collections.Counter:
    """Read the JATS documents in ``shard`` into the store, one
    ``article.xml`` at a time through a scratch file under ``work_dir``.
    Only the document model is stored.

    Returns counts of ``read``, ``skipped`` and ``error``, and ``stale``
    for documents whose XML changed since classification (``--classify``
    again first).
    """
    reader = JatsReader()
    counts: collections.Counter = collections.Counter()
    ingest_name = getattr(ingest, 'name', '')
    scratch = work_dir / f'jats-{shard[0]}of{shard[1]}'
    try:
        for record in _jats_records(store, shard, doc_ids, limit):
            doc_id = record['_id']
            doc = ingest.get(doc_id)
            xml_digest = _digest(doc, XML) if doc is not None else None
            if xml_digest is None or xml_digest != record['xml_digest']:
                counts['stale'] += 1
                continue
            if plan_jats(record, xml_digest, reader.name, reader.version,
                         force) is Action.SKIP:
                counts['skipped'] += 1
                continue
            common: Dict[str, Any] = dict(
                ingest_db=ingest_name, pdf_digest=record.get('pdf_digest'),
                xml_digest=xml_digest, xml_format=record.get('xml_format'),
                recorded_at=recorded_at)
            scratch.mkdir(parents=True, exist_ok=True)
            path = scratch / XML
            try:
                path.write_bytes(_fetch(ingest, doc_id, XML))
                document = reader.read(path, ReadContext(
                    doc_id=doc_id, source_pdf=None, recorded_at=recorded_at))
            except ValueError as error:
                message = str(error).replace(str(path), XML)
                save_outcome(store, doc_id, route=Route.ERROR,
                             error=message, **common)
                counts['error'] += 1
                continue
            save_outcome(store, doc_id, route=Route.JATS, document=document,
                         **common)
            counts['read'] += 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return counts


class SubprocessEngine:
    """Runs Docling or olmOCR in its conda env over a batch, through the
    bake-off's command builder (``ocr_bakeoff_run.tool_command``).

    ``device`` ``cpu`` hides the GPU from Docling; ``vram_limit_gib``
    holds each Docling process to that much VRAM.  ``memory_max_gib``
    runs the tool in a systemd user scope with that ``MemoryMax`` and no
    swap, so a runaway run is killed at its own limit instead of
    starving the machine; it needs a systemd user session.  The tool's
    output goes to ``<out>/tool.log``.
    """

    def __init__(self, device: str = 'cuda',
                 vram_limit_gib: Optional[float] = None,
                 run: Callable[..., Any] = subprocess.run,
                 memory_max_gib: Optional[float] = None) -> None:
        self.device = device
        self.vram_limit_gib = vram_limit_gib
        self.run = run
        self.memory_max_gib = memory_max_gib

    def __call__(self, route: Route, entries: List[Entry],
                 out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = out_dir / 'manifest.json'
        manifest.write_text(json.dumps({'version': VERSION, 'documents': [
            {'stem': e.stem, 'pdf': str(e.pdf), 'scan': e.scan,
             'doc_id': e.doc_id} for e in entries]}), encoding='utf-8')
        docling = route is Route.DOCLING
        command = tool_command(
            route.value, manifest, entries, out_dir,
            vram_limit_gib=self.vram_limit_gib if docling else None)
        assert command is not None
        if self.memory_max_gib:
            command = [
                'systemd-run', '--user', '--scope', '--quiet',
                '-p', f'MemoryMax={int(self.memory_max_gib * 1024)}M',
                '-p', 'MemorySwapMax=0', '--', *command]
        env = tool_env(route.value, None)
        if docling and self.device == 'cpu':
            env = dict(env if env is not None else os.environ)
            env['CUDA_VISIBLE_DEVICES'] = ''
        with open(out_dir / 'tool.log', 'w', encoding='utf-8') as log:
            self.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                     check=True)


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Structure OCR: classify PDFs, then run Docling or '
                    'olmOCR into skol_exp_experiment6_00_00_documents '
                    '(docs/plans/structure-ocr-runs.md).')
    passes = parser.add_mutually_exclusive_group(required=True)
    passes.add_argument('--classify', action='store_true',
                        help='record each document\'s route')
    passes.add_argument('--route',
                        choices=[r.value for r in ENGINE_ROUTES]
                        + [Route.JATS.value],
                        help='run this engine (or the JATS reader) over its '
                             'documents')
    parser.add_argument('--shard', type=parse_shard, default=(1, 1),
                        metavar='K/N', help='shard K of N (default 1/1)')
    parser.add_argument('--work-dir', type=Path, default=WORK_DIR,
                        help=f'batch scratch space (default {WORK_DIR})')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='documents per engine run (default: '
                             + ', '.join(f'{r.value} {n}' for r, n
                                         in BATCH_SIZES.items()) + ')')
    parser.add_argument('--batch-pages', type=int, default=None,
                        help='page budget per engine run; a larger '
                             'document runs alone; 0 for none (default: '
                             + ', '.join(f'{r.value} {n or "none"}'
                                         for r, n in BATCH_PAGES.items())
                             + ')')
    parser.add_argument('--documents-db', default=DOCUMENTS_DB,
                        help=f'results database (default {DOCUMENTS_DB})')
    parser.add_argument('--docling-device', choices=['cuda', 'cpu'],
                        default='cuda',
                        help='cpu hides the GPU from Docling')
    parser.add_argument('--vram-limit-gib', type=float, default=None,
                        help='VRAM cap per Docling process')
    parser.add_argument('--memory-max-gib', type=float, default=None,
                        help='host-memory cap per engine run, in a systemd '
                             'user scope; 0 for none (default: '
                             + ', '.join(f'{r.value} {g:g}' for r, g
                                         in MEMORY_MAX_GIB.items()) + ')')
    return parser


def _server(config: Mapping[str, Any]) -> Any:
    import couchdb

    server = couchdb.Server(config['couchdb_url'])
    server.resource.credentials = (config['couchdb_username'],
                                   config['couchdb_password'])
    return server


def main(argv: Optional[List[str]] = None, server: Any = None,
         run_engine: Optional[EngineRunner] = None,
         run: Callable[..., Any] = subprocess.run,
         now: Optional[str] = None) -> int:
    """Run one pass.  ``server`` (a couchdb.Server), ``run_engine``,
    ``run`` and ``now`` are replaced in tests."""
    args = build_parser().parse_args(argv)
    config = get_env_config(cli_args=args)
    if server is None:
        server = _server(config)
    ingest_name = config['ingest_db_name']
    ingest = server[ingest_name]
    if args.documents_db not in server:
        server.create(args.documents_db)
    store = server[args.documents_db]
    doc_ids = ([d.strip() for d in args.doc_ids.split(',') if d.strip()]
               if args.doc_ids else None)
    recorded_at = now or _now()
    if args.classify:
        counts = classify_pass(ingest, store, ingest_name=ingest_name,
                               recorded_at=recorded_at, doc_ids=doc_ids,
                               limit=args.limit, force=bool(args.force))
    elif args.route == Route.JATS.value:
        counts = jats_pass(ingest, store, shard=args.shard,
                           recorded_at=recorded_at, work_dir=args.work_dir,
                           doc_ids=doc_ids, limit=args.limit,
                           force=bool(args.force))
    else:
        route = Route(args.route)
        memory = (args.memory_max_gib if args.memory_max_gib is not None
                  else MEMORY_MAX_GIB[route])
        counts = engine_pass(
            ingest, store, route=route, shard=args.shard,
            recorded_at=recorded_at, work_dir=args.work_dir,
            run_engine=run_engine or SubprocessEngine(
                args.docling_device, args.vram_limit_gib,
                memory_max_gib=memory or None),
            engine_version=(docling_version(run)
                            if route is Route.DOCLING else None),
            batch_size=args.batch_size,
            batch_pages=(BATCH_PAGES[route] if args.batch_pages is None
                         else args.batch_pages or None),
            doc_ids=doc_ids, limit=args.limit,
            force=bool(args.force))
    print(json.dumps(dict(sorted(counts.items()))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
