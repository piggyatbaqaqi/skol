#!/usr/bin/env python3
"""
Review pages for the OCR bake-off's scan hand check (Trello E6-1a-2h2,
1Rc1a24L; conventions and rubrics in docs/ocr_handcheck.md).

Writes static HTML under ``<set-dir>/review/``, opened from disk with
no server:

* ``index.html``: every document, the six chosen for the operator's
  spot-check (one per group, kept in ``spotcheck.json``), and where
  each stands (transcribed, frozen, checked);
* ``<stem>.html``: each page image beside Claude's reference
  transcription, line by line; the reference against each tool's
  output (the baseline, and any batch given with ``--runs``), with the
  differences marked; the rubrics; and a structure-grade template to
  copy into ``grades/<stem>.json``.

The pages never write files.  The tool itself:

* **freezes** each new ``refs/<stem>.md`` as ``refs/<stem>.claude.md``,
  Claude's transcription as written; it never overwrites a frozen copy;
* with ``--checked STEM``, compares the operator's corrected
  ``refs/<stem>.md`` with the frozen copy and writes the counts into
  the ``spotcheck`` section of ``grades/<stem>.json``, keeping the
  rest of that file.

Usage::

    ocr_bakeoff_review.py --set-dir /data/skol/ocr-bakeoff/scans30 \\
        [--runs RUNS/20261207T...] [--checked STEM]
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ocr_bakeoff_manifest import Entry

PAGE_COMMENT_PATTERN = r'^<!--\s*page\s+(\d+)\s*-->\s*$'
RUBRIC_SECTIONS = ('Spot-check rubric (operator)', 'Structure rubric')
STRUCTURE_ITEMS = ('headings', 'apparatus', 'captions', 'tables', 'keys',
                   'emphasis', 'spaced_words', 'reading_order')


def split_reference(text: str) -> Dict[int, List[str]]:
    """A reference transcription's lines by page in the original PDF,
    without the page comments.  ValueError for text before the first
    page comment."""
    raise NotImplementedError


def compared_lines(text: str) -> List[str]:
    """The lines the spot-check counts: neither blank nor a page
    comment, trailing spaces removed."""
    raise NotImplementedError


def spotcheck_counts(claude: str, corrected: str) -> Dict[str, int]:
    """``lines`` (Claude's compared lines), and how many the operator
    ``changed``, ``added`` and ``deleted``."""
    raise NotImplementedError


def freeze(refs_dir: Path, stem: str) -> bool:
    """Copy ``refs/<stem>.md`` to ``refs/<stem>.claude.md`` unless that
    exists; True when it copied now."""
    raise NotImplementedError


def choose_spotcheck(entries: Sequence[Entry], seed: int) -> Dict[str, str]:
    """One stem per group, chosen by a seeded draw; groups in order."""
    raise NotImplementedError


def spotcheck_set(set_dir: Path, entries: Sequence[Entry],
                  seed: int) -> Dict[str, str]:
    """The spot-check choice in ``spotcheck.json``; drawn and written
    there on the first call, read back on every later one."""
    raise NotImplementedError


def record_spotcheck(set_dir: Path, stem: str,
                     checker: str = 'operator') -> Dict[str, Any]:
    """Count the operator's corrections to ``stem`` and write them as
    ``spotcheck`` in ``grades/<stem>.json``, keeping its other keys.
    FileNotFoundError when the reference or its frozen copy is
    missing."""
    raise NotImplementedError


def tool_outputs(entries: Sequence[Entry],
                 runs: Sequence[Path]) -> Dict[str, Dict[str, Path]]:
    """Each configuration's output by stem: ``baseline`` from the
    manifest's ``text``, and every ``<batch>/<config>/<stem>.md`` of
    the ``runs`` batches (a config directory counts once it has a
    ``run.json``)."""
    raise NotImplementedError


def diff_rows(reference: List[str], output: List[str]) -> List[Dict[str, str]]:
    """The output against the reference, line by line: each row's
    ``kind`` is ``same``, ``changed`` (with the reference line in
    ``reference``), ``added`` (a line the reference lacks) or
    ``missing`` (a reference line the output lacks)."""
    raise NotImplementedError


def rubric_sections(handcheck_md: str) -> str:
    """The ``RUBRIC_SECTIONS`` of docs/ocr_handcheck.md, verbatim and in
    order.  ValueError when one is missing."""
    raise NotImplementedError


def grade_template(stem: str, tools: Sequence[str],
                   pages: Sequence[int]) -> Dict[str, Any]:
    """A ``grades/<stem>.json`` to fill in: every tool, page and
    ``STRUCTURE_ITEMS`` item set to None."""
    raise NotImplementedError


def render_document(entry: Entry, set_dir: Path,
                    outputs: Dict[str, Dict[str, Path]], rubric: str,
                    spotcheck: bool) -> str:
    """The review page of one document."""
    raise NotImplementedError


def render_index(entries: Sequence[Entry], set_dir: Path,
                 chosen: Dict[str, str]) -> str:
    """The index page."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None) -> int:
    """Freeze new references, record ``--checked``, write the pages."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
