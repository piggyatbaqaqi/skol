#!/usr/bin/env python3
"""
Run OCR bake-off configurations over a manifest, then score them.

Trello JnXFTlbK (E6-1a-2).  Configurations:

* ``baseline``: today's ``article.txt`` (the manifest's ``text``),
  copied; nothing runs.
* ``docling``: ``bin/ocr_bakeoff_docling.py`` in the ``docling3.14``
  conda env.
* ``olmocr``: ``python -m olmocr.pipeline`` in the ``olmocr3.13`` env,
  with ``--markdown``.

One invocation is a set of experiments: it gets a new directory,
``<runs-dir>/<start time>/`` (e.g. ``20261130T141502``; a ``-2``, ``-3``
... suffix if that exists), holding ``batch.json`` (start time,
manifest, configurations, expected clock and each configuration's
return code) and one subdirectory per configuration (operator,
2026-11-30: rerunning never overwrites an earlier set).

A tool runs as one subprocess over the whole manifest, inside a
``GpuSampler``, so its timing includes model loading.  Into its
configuration's directory the runner writes:

* ``<stem>.md`` (or ``.txt`` for the baseline), the output the scorer
  reads;
* ``gpu.csv``, the nvidia-smi samples;
* ``run.json``: configuration, settings, return code, seconds, pages,
  pages per minute, the GPU clock and VRAM summary, the estimates at
  ``--expected-sm-clock`` (see ``gpu_clock.scale_metric``), and a sha256
  per output;
* ``scores.json``: ``ocr_bakeoff_score.score`` for each document with a
  TaxPub XML.

Raw outputs stay outside git (operator, 2026-11-30); ``run.json`` holds
the hashes and settings that go into git.

Usage::

    ocr_bakeoff_run.py --manifest /data/skol/ocr-bakeoff/smoke/manifest.json \\
        --config baseline docling olmocr \\
        --runs-dir /data/skol/ocr-bakeoff/smoke/runs
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from gpu_clock import ClockSummary
from ocr_bakeoff_manifest import Entry

CONFIGS = ('baseline', 'docling', 'olmocr')
DOCLING_ENV = 'docling3.14'
OLMOCR_ENV = 'olmocr3.13'
OLMOCR_SETTINGS: Dict[str, Any] = {
    'model': 'allenai/olmOCR-2-7B-1025-FP8',
    'gpu_memory_utilization': 0.85,
    'markdown': True,
}


def batch_dir(runs_dir: Path, started: datetime) -> Path:
    """Create and return ``runs_dir / <started as %Y%m%dT%H%M%S>``,
    adding ``-2``, ``-3`` ... when that directory already exists."""
    raise NotImplementedError


def page_count(pdf: Path) -> int:
    """The number of pages in ``pdf`` (PyMuPDF)."""
    raise NotImplementedError


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    raise NotImplementedError


def tool_command(config: str, manifest: Path, entries: List[Entry],
                 out_dir: Path) -> Optional[List[str]]:
    """The subprocess command line for ``config``; None for the
    baseline, which runs nothing.  olmOCR's workspace is
    ``out_dir / 'workspace'``."""
    raise NotImplementedError


def collect_outputs(config: str, entries: List[Entry],
                    out_dir: Path) -> Dict[str, Path]:
    """Put each document's output at ``out_dir / <stem>.md`` (``.txt``
    for the baseline) and return those paths by stem.

    Docling writes there already; olmOCR's markdown is copied out of its
    workspace; the baseline's ``text`` is copied.  A document with no
    output is left out.
    """
    raise NotImplementedError


def run_config(config: str, manifest: Path, entries: List[Entry],
               out_dir: Path, expected_sm_mhz: Optional[float],
               run: Optional[Callable[..., Any]] = None,
               sampler: Optional[Callable[[Path], Any]] = None,
               now: Optional[Callable[[], float]] = None,
               ) -> Dict[str, Any]:
    """Run ``config`` and return the run.json report.

    ``run`` (default subprocess.run), ``sampler`` (default GpuSampler,
    given the gpu.csv path) and ``now`` (default time.time) are
    replaceable for tests.  The baseline is not sampled
    and has no timing.  The estimates are None when no GPU sample was
    busy or ``expected_sm_mhz`` is None.  Report keys: ``config``, ``settings``, ``returncode``,
    ``seconds``, ``pages``, ``pages_per_min``, ``gpu`` (the summary),
    ``expected_sm_mhz``, ``est_pages_per_min``, ``est_seconds``,
    ``outputs`` (stem -> sha256) and ``missing`` (stems with no output).
    """
    raise NotImplementedError


def summary_dict(summary: ClockSummary) -> Dict[str, Any]:
    """A ``ClockSummary`` as a JSON-ready dict."""
    raise NotImplementedError


def score_outputs(config: str, entries: List[Entry],
                  outputs: Dict[str, Path]) -> Dict[str, Any]:
    """Score each output whose entry has a TaxPub XML.  The baseline is
    read as plain text, the others as markdown."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None) -> int:
    """Run each ``--config`` into a new batch directory: ``run.json``
    (the report plus ``manifest``) and ``scores.json`` per
    configuration, ``batch.json`` for the set; 0 unless a tool failed.

    ``--expected-sm-clock`` defaults to the GPU's rated maximum
    (``gpu_clock.max_sm_clock``); the baseline needs no clock, so it
    asks nvidia-smi nothing.
    """
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
