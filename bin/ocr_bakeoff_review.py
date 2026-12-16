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
import difflib
import html
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from markdown_it import MarkdownIt

from env_config import common_parser, get_env_config
from ocr_bakeoff_manifest import Entry, load_manifest

PAGE_COMMENT_PATTERN = r'^<!--\s*page\s+(\d+)\s*-->\s*$'
PAGE_COMMENT = re.compile(PAGE_COMMENT_PATTERN)
RUBRIC_SECTIONS = ('Spot-check rubric (operator)', 'Structure rubric')
STRUCTURE_ITEMS = ('headings', 'apparatus', 'captions', 'tables', 'keys',
                   'emphasis', 'spaced_words', 'reading_order')
HANDCHECK_MD = Path(__file__).resolve().parent.parent / 'docs' / \
    'ocr_handcheck.md'
REVIEW_DIR = 'review'
SPOTCHECK_FILE = 'spotcheck.json'

CSS = """
body { font-family: sans-serif; margin: 1em; }
.page { display: flex; gap: 1em; align-items: flex-start;
        border-top: 1px solid #999; padding-top: 1em; }
.page img { width: 48%; border: 1px solid #ccc; }
.page ol { width: 50%; font-family: serif; font-size: 15px; }
.page li { white-space: pre-wrap; }
table.diff { border-collapse: collapse; font-family: serif; }
table.diff td { padding: 0 .5em; white-space: pre-wrap;
                vertical-align: top; }
tr.changed { background: #fff3b0; }
tr.added { background: #ffd6d6; }
tr.missing { background: #d6e4ff; }
pre { white-space: pre-wrap; background: #f6f6f6; padding: .5em; }
td.mark { color: #a00; font-weight: bold; }
.rubric table { border-collapse: collapse; }
.rubric th, .rubric td { border: 1px solid #ccc; padding: .2em .5em;
                         vertical-align: top; }
"""


def split_reference(text: str) -> Dict[int, List[str]]:
    """A reference transcription's lines by page in the original PDF,
    without the page comments.  ValueError for text before the first
    page comment."""
    pages: Dict[int, List[str]] = {}
    current: Optional[List[str]] = None
    for line in text.splitlines():
        match = PAGE_COMMENT.match(line)
        if match:
            current = pages.setdefault(int(match.group(1)), [])
        elif current is not None:
            current.append(line)
        elif line.strip():
            raise ValueError(f'text before the first page comment: '
                             f'{line!r}')
    return pages


def compared_lines(text: str) -> List[str]:
    """The lines the spot-check counts: neither blank nor a page
    comment, trailing spaces removed."""
    return [line.rstrip() for line in text.splitlines()
            if line.strip() and not PAGE_COMMENT.match(line)]


def _opcodes(a: List[str], b: List[str]) -> List[Any]:
    return difflib.SequenceMatcher(None, a, b,
                                   autojunk=False).get_opcodes()


def spotcheck_counts(claude: str, corrected: str) -> Dict[str, int]:
    """``lines`` (Claude's compared lines), and how many the operator
    ``changed``, ``added`` and ``deleted``."""
    before, after = compared_lines(claude), compared_lines(corrected)
    counts = {'lines': len(before), 'changed': 0, 'added': 0,
              'deleted': 0}
    for tag, i1, i2, j1, j2 in _opcodes(before, after):
        old, new = i2 - i1, j2 - j1
        if tag == 'replace':
            counts['changed'] += min(old, new)
            counts['deleted'] += max(old - new, 0)
            counts['added'] += max(new - old, 0)
        elif tag == 'delete':
            counts['deleted'] += old
        elif tag == 'insert':
            counts['added'] += new
    return counts


def freeze(refs_dir: Path, stem: str) -> bool:
    """Copy ``refs/<stem>.md`` to ``refs/<stem>.claude.md`` unless that
    exists; True when it copied now."""
    reference = refs_dir / f'{stem}.md'
    frozen = refs_dir / f'{stem}.claude.md'
    if frozen.exists() or not reference.is_file():
        return False
    shutil.copyfile(reference, frozen)
    return True


def choose_spotcheck(entries: Sequence[Entry], seed: int) -> Dict[str, str]:
    """One stem per group, chosen by a seeded draw; groups in order."""
    by_group: Dict[str, List[str]] = {}
    for entry in entries:
        if entry.group is not None:
            by_group.setdefault(entry.group, []).append(entry.stem)
    return {group: random.Random(f'{seed}:spotcheck:{group}').choice(
        sorted(stems)) for group, stems in by_group.items()}


def spotcheck_set(set_dir: Path, entries: Sequence[Entry],
                  seed: int) -> Dict[str, str]:
    """The spot-check choice in ``spotcheck.json``; drawn and written
    there on the first call, read back on every later one."""
    path = set_dir / SPOTCHECK_FILE
    if path.is_file():
        chosen: Dict[str, str] = json.loads(
            path.read_text(encoding='utf-8'))['chosen']
        return chosen
    chosen = choose_spotcheck(entries, seed)
    path.write_text(json.dumps({'seed': seed, 'chosen': chosen},
                               indent=1) + '\n', encoding='utf-8')
    return chosen


def _read_json(path: Path) -> Dict[str, Any]:
    data: Dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return data


def record_spotcheck(set_dir: Path, stem: str,
                     checker: str = 'operator') -> Dict[str, Any]:
    """Count the operator's corrections to ``stem`` and write them as
    ``spotcheck`` in ``grades/<stem>.json``, keeping its other keys.
    FileNotFoundError when the reference or its frozen copy is
    missing."""
    refs = set_dir / 'refs'
    claude = (refs / f'{stem}.claude.md').read_text(encoding='utf-8')
    corrected = (refs / f'{stem}.md').read_text(encoding='utf-8')
    spot: Dict[str, Any] = {'checker': checker,
                            **spotcheck_counts(claude, corrected)}
    grades_dir = set_dir / 'grades'
    grades_dir.mkdir(parents=True, exist_ok=True)
    path = grades_dir / f'{stem}.json'
    grades = _read_json(path) if path.is_file() else {'stem': stem}
    grades['spotcheck'] = spot
    path.write_text(json.dumps(grades, indent=1, ensure_ascii=False)
                    + '\n', encoding='utf-8')
    return spot


def tool_outputs(entries: Sequence[Entry],
                 runs: Sequence[Path]) -> Dict[str, Dict[str, Path]]:
    """Each configuration's output by stem: ``baseline`` from the
    manifest's ``text``, and every ``<batch>/<config>/<stem>.md`` of
    the ``runs`` batches (a config directory counts once it has a
    ``run.json``)."""
    found: Dict[str, Dict[str, Path]] = {}
    for entry in entries:
        if entry.text is not None and entry.text.is_file():
            found.setdefault('baseline', {})[entry.stem] = entry.text
    for batch in runs:
        for config_dir in sorted(Path(batch).iterdir()):
            if not (config_dir / 'run.json').is_file():
                continue
            suffix = '.txt' if config_dir.name == 'baseline' else '.md'
            for entry in entries:
                path = config_dir / f'{entry.stem}{suffix}'
                if path.is_file():
                    found.setdefault(config_dir.name, {}).setdefault(
                        entry.stem, path)
    return found


def diff_rows(reference: List[str], output: List[str]) -> List[Dict[str, str]]:
    """The output against the reference, line by line: each row's
    ``kind`` is ``same``, ``changed`` (with the reference line in
    ``reference``), ``added`` (a line the reference lacks) or
    ``missing`` (a reference line the output lacks)."""
    rows: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in _opcodes(reference, output):
        old, new = reference[i1:i2], output[j1:j2]
        if tag == 'equal':
            rows.extend({'kind': 'same', 'line': line} for line in new)
            continue
        for k in range(max(len(old), len(new))):
            if k < len(old) and k < len(new):
                rows.append({'kind': 'changed', 'line': new[k],
                             'reference': old[k]})
            elif k < len(new):
                rows.append({'kind': 'added', 'line': new[k]})
            else:
                rows.append({'kind': 'missing', 'line': old[k]})
    return rows


def rubric_sections(handcheck_md: str) -> str:
    """The ``RUBRIC_SECTIONS`` of docs/ocr_handcheck.md, verbatim and in
    order.  ValueError when one is missing."""
    sections: Dict[str, List[str]] = {}
    current: Optional[List[str]] = None
    for line in handcheck_md.splitlines():
        if line.startswith('## '):
            current = sections.setdefault(line[3:].strip(), [])
        if current is not None:
            current.append(line)
    missing = [title for title in RUBRIC_SECTIONS if title not in sections]
    if missing:
        raise ValueError(f'no section {missing} in the hand-check doc')
    return '\n\n'.join('\n'.join(sections[title]).rstrip()
                       for title in RUBRIC_SECTIONS) + '\n'


def rubric_html(rubric: str) -> str:
    """The rubric Markdown as HTML (CommonMark with tables); raw HTML in
    the Markdown is shown as text, never passed through."""
    renderer = MarkdownIt('commonmark', {'html': False}).enable('table')
    rendered: str = renderer.render(rubric)
    return rendered


def grade_template(stem: str, tools: Sequence[str],
                   pages: Sequence[int]) -> Dict[str, Any]:
    """A ``grades/<stem>.json`` to fill in: every tool, page and
    ``STRUCTURE_ITEMS`` item set to None."""
    return {'stem': stem,
            'structure': {'grader': 'claude', 'tools': {
                tool: {str(page): {item: None for item in STRUCTURE_ITEMS}
                       for page in pages}
                for tool in tools}}}


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _pages_of(entry: Entry, set_dir: Path) -> List[int]:
    if entry.source_pages is not None:
        first, last = entry.source_pages
        return list(range(first, last + 1))
    return sorted(int(p.stem.split('-')[-1]) for p in
                  (set_dir / 'pages' / entry.stem).glob('page-*.png'))


def _diff_table(rows: List[Dict[str, str]]) -> str:
    out = ['<table class="diff"><tr><th>output</th>'
           '<th>reference</th></tr>']
    for row in rows:
        kind = row['kind']
        line = '' if kind == 'missing' else row['line']
        ref = row.get('reference', row['line'] if kind == 'missing' else '')
        out.append(f'<tr class="{kind}"><td>{_esc(line)}</td>'
                   f'<td>{_esc(ref)}</td></tr>')
    out.append('</table>')
    return '\n'.join(out)


def _tally(rows: List[Dict[str, str]]) -> str:
    kinds = [row['kind'] for row in rows]
    return ', '.join(f'{kinds.count(k)} {k}'
                     for k in ('changed', 'added', 'missing'))


def _document(title: str, body: List[str]) -> str:
    return ('<!DOCTYPE html>\n<html><head><meta charset="utf-8">'
            f'<title>{_esc(title)}</title><style>{CSS}</style></head>'
            '<body>\n' + '\n'.join(body) + '\n</body></html>\n')


def render_document(entry: Entry, set_dir: Path,
                    outputs: Dict[str, Dict[str, Path]], rubric: str,
                    spotcheck: bool) -> str:
    """The review page of one document."""
    stem = entry.stem
    refs = set_dir / 'refs'
    ref_path = refs / f'{stem}.md'
    ref_text = (ref_path.read_text(encoding='utf-8')
                if ref_path.is_file() else None)
    pages = _pages_of(entry, set_dir)
    body = ['<p><a href="index.html">index</a></p>',
            f'<h1>{_esc(stem)}</h1>',
            f'<p>group {_esc(str(entry.group))}, '
            f'{_esc(str(entry.dpi))} DPI, '
            f'PDF pages {pages[0] if pages else "?"}–'
            f'{pages[-1] if pages else "?"}</p>']
    if ref_text is None:
        body.append('<p><strong>not transcribed yet</strong></p>')
    by_page = split_reference(ref_text) if ref_text is not None else {}

    if spotcheck:
        body.append('<h2>Operator spot-check</h2>')
        frozen = refs / f'{stem}.claude.md'
        if ref_text is None or not frozen.is_file():
            body.append('<p>Not frozen yet: nothing to check.</p>')
        else:
            claude = frozen.read_text(encoding='utf-8')
            counts = spotcheck_counts(claude, ref_text)
            body.append(
                f'<p>Correct <code>refs/{_esc(stem)}.md</code> in an '
                f'editor, then run <code>ocr_bakeoff_review.py --checked '
                f'{_esc(stem)}</code>.  So far: {counts["lines"]} lines, '
                f'{counts["changed"]} changed, {counts["added"]} added, '
                f'{counts["deleted"]} deleted.</p>')
            rows = [r for r in diff_rows(compared_lines(claude),
                                         compared_lines(ref_text))
                    if r['kind'] != 'same']
            if rows:
                body.append('<p>Corrections (output = corrected, '
                            'reference = Claude):</p>')
                body.append(_diff_table(rows))

    body.append('<h2>Pages</h2>')
    for page in pages:
        image = f'../pages/{stem}/page-{page:03d}.png'
        lines = by_page.get(page)
        if lines is None:
            text = ('<p>not transcribed yet</p>' if ref_text is None
                    else '<p>no lines for this page</p>')
        else:
            text = '<ol>' + ''.join(f'<li>{_esc(line)}</li>'
                                    for line in lines) + '</ol>'
        body.append(f'<h3>PDF page {page}</h3><div class="page">'
                    f'<img src="{image}" alt="PDF page {page}" '
                    f'loading="lazy">{text}</div>')

    tools = [c for c in sorted(outputs, key=lambda c: (c != 'baseline', c))
             if stem in outputs[c]]
    body.append('<h2>Tool outputs against the reference</h2>')
    reference = compared_lines(ref_text) if ref_text is not None else []
    for config in tools:
        output = compared_lines(outputs[config][stem].read_text(
            encoding='utf-8', errors='replace'))
        rows = diff_rows(reference, output)
        body.append(f'<details><summary>{_esc(config)}: {_tally(rows)}'
                    f'</summary>{_diff_table(rows)}</details>')

    body.append('<h2>Rubrics</h2>')
    body.append(f'<div class="rubric">{rubric_html(rubric)}</div>')
    body.append(f'<h2>Grade template for grades/{_esc(stem)}.json</h2>')
    template = json.dumps(grade_template(stem, tools, pages), indent=1,
                          ensure_ascii=False)
    body.append(f'<pre>{_esc(template)}</pre>')
    return _document(stem, body)


def _status(set_dir: Path, stem: str) -> str:
    refs = set_dir / 'refs'
    grades = set_dir / 'grades' / f'{stem}.json'
    if grades.is_file() and 'spotcheck' in _read_json(grades):
        return 'checked'
    if (refs / f'{stem}.md').is_file():
        frozen = (refs / f'{stem}.claude.md').is_file()
        return 'transcribed, frozen' if frozen else 'transcribed'
    return 'not transcribed'


def render_index(entries: Sequence[Entry], set_dir: Path,
                 chosen: Dict[str, str]) -> str:
    """The index page."""
    picked = set(chosen.values())
    body = ['<h1>Scan hand check</h1>',
            '<p>Spot-check documents (one per group) are marked '
            '<strong>spot-check</strong>.</p>',
            '<table class="diff"><tr><th></th><th>document</th>'
            '<th>group</th><th>pages</th><th>status</th></tr>']
    for entry in entries:
        pages = ('–'.join(str(p) for p in entry.source_pages)
                 if entry.source_pages else '')
        mark = 'spot-check' if entry.stem in picked else ''
        body.append(
            f'<tr><td class="mark">{mark}</td>'
            f'<td><a href="{_esc(entry.stem)}.html">{_esc(entry.stem)}'
            f'</a></td><td>{_esc(str(entry.group))}</td>'
            f'<td>{pages}</td><td>{_status(set_dir, entry.stem)}</td></tr>')
    body.append('</table>')
    return _document('Scan hand check', body)


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Write the scan hand-check review pages '
                    '(Trello E6-1a-2h2).')
    parser.add_argument('--set-dir', required=True, type=Path,
                        help='the scan set (ocr_bakeoff_scans.py --out-dir)')
    parser.add_argument('--runs', nargs='*', type=Path, default=[],
                        help='bake-off batch directories with tool outputs')
    parser.add_argument('--checked', default=None, metavar='STEM',
                        help="record the operator's spot-check of STEM")
    parser.add_argument('--seed', type=int, default=None,
                        help='seed for the spot-check choice (default: '
                             "the set's seed in scans.json)")
    parser.add_argument('--rubric', type=Path, default=HANDCHECK_MD,
                        help=f'hand-check doc (default {HANDCHECK_MD})')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Freeze new references, record ``--checked``, write the pages."""
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    set_dir: Path = args.set_dir
    entries = load_manifest(set_dir / 'manifest.json')
    stems = [entry.stem for entry in entries]
    refs = set_dir / 'refs'
    if args.checked is not None:
        if args.checked not in stems:
            print(f'{args.checked}: not in the set', file=sys.stderr)
            return 1
        if not (refs / f'{args.checked}.claude.md').is_file():
            print(f'{args.checked}: never frozen; nothing to compare '
                  f'the corrections with', file=sys.stderr)
            return 1
        spot = record_spotcheck(set_dir, args.checked)
        print(f'{args.checked}: {spot["lines"]} lines, '
              f'{spot["changed"]} changed, {spot["added"]} added, '
              f'{spot["deleted"]} deleted')
    for stem in stems:
        if freeze(refs, stem):
            print(f'{stem}: frozen as refs/{stem}.claude.md')
    seed = args.seed
    if seed is None:
        scans = set_dir / 'scans.json'
        seed = _read_json(scans).get('seed') if scans.is_file() else None
    if seed is None:
        print('no --seed and no seed in scans.json', file=sys.stderr)
        return 1
    chosen = spotcheck_set(set_dir, entries, int(seed))
    rubric = rubric_sections(args.rubric.read_text(encoding='utf-8'))
    outputs = tool_outputs(entries, args.runs)
    review = set_dir / REVIEW_DIR
    review.mkdir(parents=True, exist_ok=True)
    picked = set(chosen.values())
    for entry in entries:
        (review / f'{entry.stem}.html').write_text(
            render_document(entry, set_dir, outputs, rubric,
                            entry.stem in picked), encoding='utf-8')
    (review / 'index.html').write_text(
        render_index(entries, set_dir, chosen), encoding='utf-8')
    print(f'{review / "index.html"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
