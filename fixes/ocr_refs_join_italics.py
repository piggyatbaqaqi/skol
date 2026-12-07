#!/usr/bin/env python3
"""Rewrite italic runs closed and reopened at a line break as one run.

``docs/ocr_handcheck.md`` (5da6682, operator 2026-12-07) says an
italic run stays open across line breaks::

    auf *Carduus            not    auf *Carduus*
    crispus* lebende               *crispus* lebende

Some reference transcriptions in the scan hand-check set used the old
close-and-reopen form.  This joins each such pair, in every
``refs/<stem>.md`` *and* its frozen ``refs/<stem>.claude.md``, so the
operator's spot-check counts real corrections rather than this
convention change.

A pair is joined only where one line ends with a closing ``*`` and
the next begins with an opening ``*``, neither line is structural
(blank, ``<!-- page -->``, ``{{head}}``/``{{caption}}``, ``# heading``,
``| table``), and the pair isn't two lines that are each wholly one
italic run without a hyphen at the break: those may be separate names
in a list, so they are reported and left alone.  ``\\*``, bold
``**`` and ``***``, and asterisks inside ``^{...}``/``_{...}`` are
not emphasis marks.

One-shot, hence ``fixes/``.  Idempotent: a second run finds nothing.

Usage::

    fixes/ocr_refs_join_italics --dry-run
    fixes/ocr_refs_join_italics --set-dir /data/skol/ocr-bakeoff/scans30
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

DEFAULT_SET_DIR = Path('/data/skol/ocr-bakeoff/scans30')


@dataclass(frozen=True)
class Change:
    """One line pair: joined, or left for the operator to look at."""

    line: int  # 1-based number of the first line of the pair
    kind: str  # 'joined' or 'skipped'
    before: Tuple[str, str]
    after: Tuple[str, str]


def emphasis_marks(line: str) -> List[int]:
    """Indexes of the single ``*`` emphasis marks in ``line``."""
    raise NotImplementedError


def is_structural(line: str) -> bool:
    """True for a line an italic run may not continue across."""
    raise NotImplementedError


def ends_with_close(line: str) -> bool:
    """True when the line's last emphasis mark closes a run and is the
    line's last character."""
    raise NotImplementedError


def starts_with_open(line: str) -> bool:
    """True when the line's first emphasis mark opens a run and is the
    line's first character."""
    raise NotImplementedError


def whole_run(line: str) -> bool:
    """True when the whole line is exactly one italic run."""
    raise NotImplementedError


def join_italic_runs(text: str) -> Tuple[str, List[Change]]:
    """Join every close-and-reopen pair in ``text``."""
    raise NotImplementedError


def fix_file(path: Path, apply: bool) -> List[Change]:
    """Join the pairs in one file; write it only when ``apply``."""
    raise NotImplementedError


def reference_files(set_dir: Path) -> List[Path]:
    """Every ``refs/*.md`` in the set, frozen copies included, sorted."""
    raise NotImplementedError


def main(argv: Optional[Sequence[str]] = None) -> int:
    from env_config import common_parser, get_env_config

    parser = argparse.ArgumentParser(
        description=(__doc__ or '').splitlines()[0],
        parents=[common_parser()],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # --dry-run comes from common_parser().
    parser.add_argument(
        '--set-dir', type=Path, default=DEFAULT_SET_DIR,
        help=f'Scan set (default {DEFAULT_SET_DIR}).',
    )
    args = parser.parse_args(argv)
    get_env_config(cli_args=args)
    raise NotImplementedError


if __name__ == '__main__':
    sys.exit(main())
