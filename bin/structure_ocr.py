#!/usr/bin/env python3
"""
Structure OCR over an ingest database: classify each PDF, then run
Docling or olmOCR and store the document model (Trello 8Es69klb,
E6-1a-4).  Design: docs/plans/structure-ocr-runs.md.

Two passes:

* ``--classify`` records each document's route in
  ``skol_exp_experiment6_documents`` (``ingestors/structure_store.py``):
  ``jats`` for a JATS-family ``article.xml`` (the PDF is not read),
  otherwise ``docling``, ``olmocr``, ``empty`` or ``error`` from
  ``ingestors/pdf_kind.py``.
* ``--route docling|olmocr [--shard K/N]`` runs the engine over that
  route's documents in shard K of N (``sha256(doc_id) mod N``), in
  batches of ``--batch-size``, reads each output with the route's reader
  and stores the model and the raw output.

The ingest database is only read.  Re-runs skip unchanged documents and
re-read stored output for a new reader version
(``structure_store.plan``); ``--force`` reruns.

Usage::

    structure_ocr.py --classify
    parallel -j 4 structure_ocr.py --route docling --shard {}/4 ::: 1 2 3 4
    structure_ocr.py --route olmocr

Skeleton: tests in structure_ocr_test.py.
"""
from __future__ import annotations

import argparse
import collections
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

# Allow running as a script: the repo root (ingestors) and bin/.
if __name__ == '__main__' and __package__ is None:
    for _path in (Path(__file__).resolve().parent.parent,
                  Path(__file__).resolve().parent):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

from ingestors.structure_store import Route  # noqa: E402
from ocr_bakeoff_manifest import Entry  # noqa: E402

WORK_DIR = Path('/data/skol/structure-ocr')
BATCH_SIZE = 50

# Runs one engine over a batch: (route, entries, output directory).
# Docling writes ``<out>/<stem>.docling.json``; olmOCR writes its results
# JSONL under ``<out>/workspace/results/``.
EngineRunner = Callable[[Route, List[Entry], Path], None]


def parse_shard(text: str) -> Tuple[int, int]:
    """``K/N`` as ``(K, N)``, 1 <= K <= N.

    Raises:
        ValueError: Otherwise.
    """
    raise NotImplementedError


def shard_of(doc_id: str, shards: int) -> int:
    """The 1-based shard of ``doc_id``: ``sha256(doc_id) mod shards``
    plus one."""
    raise NotImplementedError


def docling_version(run: Callable[..., Any] = subprocess.run) -> str:
    """The Docling version installed in the Docling conda env."""
    raise NotImplementedError


def classify_pass(ingest: Any, store: Any, *, ingest_name: str,
                  recorded_at: str,
                  doc_ids: Optional[Sequence[str]] = None,
                  limit: Optional[int] = None,
                  force: bool = False) -> collections.Counter:
    """Record the route of each ingest document with an ``article.pdf``.

    Returns counts by route, plus ``skipped`` for unchanged documents.
    """
    raise NotImplementedError


def engine_pass(ingest: Any, store: Any, *, route: Route,
                shard: Tuple[int, int], recorded_at: str, work_dir: Path,
                run_engine: EngineRunner,
                engine_version: Optional[str] = None,
                batch_size: int = BATCH_SIZE,
                doc_ids: Optional[Sequence[str]] = None,
                limit: Optional[int] = None,
                force: bool = False) -> collections.Counter:
    """Run ``route``'s engine over its documents in ``shard`` and store
    the results.

    Returns counts of ``read``, ``reread``, ``skipped`` and ``error``.

    Raises:
        ValueError: For a route without an engine, or Docling without
            ``engine_version``.
    """
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The strict command-line parser."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None, server: Any = None,
         run_engine: Optional[EngineRunner] = None,
         run: Callable[..., Any] = subprocess.run,
         now: Optional[str] = None) -> int:
    """Run one pass.  ``server`` (a couchdb.Server), ``run_engine``,
    ``run`` and ``now`` are replaced in tests."""
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
