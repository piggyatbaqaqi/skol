#!/usr/bin/env python3
"""
Summarise OCR bake-off runs across documents and configurations.

Part of the OCR bake-off (Trello JnXFTlbK, E6-1a-2).
``ocr_bakeoff_run.py`` writes one batch directory per run, with a
``<config>/run.json`` and ``<config>/scores.json`` for each tool.  This
tool reads one or more batches, merges batches of the same
configuration (the Granite pilot and the Granite 6–25 run, say), and
compares the configurations on the documents they **all** scored.

* Count measures are pooled: numerators summed over the documents,
  divided by the denominators summed (so a document with 100 headings
  weighs more than one with 2).  A measure no document has is None.
* ``pairwise_order`` and word precision/recall are means over the
  documents.
* Speed is pages per minute over every merged batch of a configuration,
  documents shared or not; None for the baseline, which is not timed.

Usage::

    ocr_bakeoff_summary.py RUNS/20261204T213120 \\
        RUNS-granite-pilot/20261204T213056 \\
        RUNS-granite-6to25/20261204T221142
    ocr_bakeoff_summary.py BATCH ... --format json
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ConfigRun:
    """One configuration's results: ``scores`` maps a document stem to
    ``ocr_bakeoff_score.score``; ``seconds`` is None if untimed."""
    config: str
    scores: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    seconds: Optional[float] = None
    pages: int = 0


def load_batch(batch: Path) -> Dict[str, ConfigRun]:
    """Each subdirectory of ``batch`` with a run.json, by config."""
    raise NotImplementedError


def merge(batches: List[Dict[str, ConfigRun]]) -> Dict[str, ConfigRun]:
    """Batches combined by configuration; ValueError if a document was
    scored twice for one configuration."""
    raise NotImplementedError


def shared_docs(runs: Dict[str, ConfigRun]) -> List[str]:
    """The documents every configuration scored, sorted."""
    raise NotImplementedError


def pool(scores: Dict[str, Dict[str, Any]],
         docs: List[str]) -> Dict[str, Optional[float]]:
    """Every measure over ``docs``, keyed ``<group>.<measure>``."""
    raise NotImplementedError


def pages_per_min(run: ConfigRun) -> Optional[float]:
    """Pages per minute, or None when untimed."""
    raise NotImplementedError


def summarize(runs: Dict[str, ConfigRun]) -> Dict[str, Any]:
    """``documents`` (the shared stems) and ``configs``: per
    configuration, ``measures`` (``pool``) and ``pages_per_min``."""
    raise NotImplementedError


def render_markdown(summary: Dict[str, Any]) -> str:
    """A markdown table: one row per measure, one column per
    configuration."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None) -> int:
    """Print the summary of the batches named on the command line."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
