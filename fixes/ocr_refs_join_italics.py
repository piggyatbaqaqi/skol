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
    marks: List[int] = []
    i = 0
    in_script = False
    while i < len(line):
        c = line[i]
        if c == '\\':
            i += 2
            continue
        if in_script:
            in_script = c != '}'
            i += 1
            continue
        if c in '^_' and line[i + 1:i + 2] == '{':
            in_script = True
            i += 2
            continue
        if c == '*':
            j = i
            while j < len(line) and line[j] == '*':
                j += 1
            if j - i == 1:
                marks.append(i)
            i = j
            continue
        i += 1
    return marks


def is_structural(line: str) -> bool:
    """True for a line an italic run may not continue across."""
    stripped = line.strip()
    return (not stripped
            or stripped.startswith(('<!--', '{{', '#', '|')))


def ends_with_close(line: str) -> bool:
    """True when the line's last emphasis mark closes a run and is the
    line's last character."""
    marks = emphasis_marks(line)
    return (len(marks) >= 2 and len(marks) % 2 == 0
            and marks[-1] == len(line.rstrip()) - 1)


def starts_with_open(line: str) -> bool:
    """True when the line's first emphasis mark opens a run and is the
    line's first character."""
    marks = emphasis_marks(line)
    return (len(marks) >= 2 and len(marks) % 2 == 0
            and marks[0] == len(line) - len(line.lstrip()))


def whole_run(line: str) -> bool:
    """True when the whole line is exactly one italic run."""
    stripped = line.strip()
    return emphasis_marks(stripped) == [0, len(stripped) - 1] \
        and len(stripped) > 1


def join_italic_runs(text: str) -> Tuple[str, List[Change]]:
    """Join every close-and-reopen pair in ``text``."""
    original = text.split('\n')
    lines = list(original)
    changes: List[Change] = []
    for i in range(len(original) - 1):
        a, b = original[i], original[i + 1]
        if is_structural(a) or is_structural(b):
            continue
        if not (ends_with_close(a) and starts_with_open(b)):
            continue
        if (whole_run(a) and whole_run(b)
                and not a.rstrip()[:-1].endswith('-')):
            changes.append(Change(i + 1, 'skipped', (a, b), (a, b)))
            continue
        last = emphasis_marks(lines[i])[-1]
        lines[i] = lines[i][:last] + lines[i][last + 1:]
        first = emphasis_marks(lines[i + 1])[0]
        lines[i + 1] = lines[i + 1][:first] + lines[i + 1][first + 1:]
        changes.append(Change(i + 1, 'joined', (a, b),
                              (lines[i], lines[i + 1])))
    return '\n'.join(lines), changes


def fix_file(path: Path, apply: bool) -> List[Change]:
    """Join the pairs in one file; write it only when ``apply``."""
    text = path.read_text(encoding='utf-8')
    fixed, changes = join_italic_runs(text)
    if apply and fixed != text:
        path.write_text(fixed, encoding='utf-8')
    return changes


def reference_files(set_dir: Path) -> List[Path]:
    """Every ``refs/*.md`` in the set, frozen copies included, sorted."""
    return sorted((set_dir / 'refs').glob('*.md'))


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

    refs = args.set_dir / 'refs'
    if not refs.is_dir():
        print(f'error: {refs} not found', file=sys.stderr)
        return 2
    apply = not args.dry_run
    joined = skipped = 0
    for path in reference_files(args.set_dir):
        for change in fix_file(path, apply=apply):
            print(f'{path.name}:{change.line} {change.kind}: '
                  f'{change.before[0]!r} / {change.before[1]!r}')
            if change.kind == 'joined':
                joined += 1
            else:
                skipped += 1
    verb = 'would join' if not apply else 'joined'
    print(f'{verb} {joined} pairs; {skipped} left for review')
    return 0


if __name__ == '__main__':
    sys.exit(main())
