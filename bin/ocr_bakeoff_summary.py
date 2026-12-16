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
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from env_config import common_parser, get_env_config
from ocr_bakeoff_run import CONFIGS

# (key, label) for every measure, in table order.
HEADING_KINDS = ('sec', 'treatment-sec')
MEASURES: List[Tuple[str, str]] = [
    ('headings.sec.as_heading', 'Section headings as headings'),
    ('headings.sec.at_block_start', 'Section headings at block start'),
    ('headings.treatment-sec.as_heading',
     'Treatment headings as headings'),
    ('headings.treatment-sec.at_block_start',
     'Treatment headings at block start'),
    ('italics.all', 'Italics found'),
    ('italics.taxon', 'Taxon italics found'),
    ('reading_order.found', 'Paragraphs found'),
    ('reading_order.pairwise_order', 'Paragraph pairs in order (mean)'),
    ('tables.cells', 'Table cells found'),
    ('captions.separate', 'Captions separate'),
    ('captions.merged', 'Captions merged'),
    ('captions.missing', 'Captions missing'),
    ('words.precision', 'Word precision (mean)'),
    ('words.recall', 'Word recall (mean)'),
]


@dataclass
class ConfigRun:
    """One configuration's results: ``scores`` maps a document stem to
    ``ocr_bakeoff_score.score``; ``seconds`` is None if untimed."""
    config: str
    scores: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    seconds: Optional[float] = None
    pages: int = 0


def _read_json(path: Path) -> Any:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_batch(batch: Path) -> Dict[str, ConfigRun]:
    """Each subdirectory of ``batch`` with a run.json, by config."""
    runs: Dict[str, ConfigRun] = {}
    for out in sorted(p for p in batch.iterdir() if p.is_dir()):
        if not (out / 'run.json').is_file():
            continue
        report = _read_json(out / 'run.json')
        scores_path = out / 'scores.json'
        scores = _read_json(scores_path) if scores_path.is_file() else {}
        config = str(report.get('config') or out.name)
        runs[config] = ConfigRun(config, scores, report.get('seconds'),
                                 int(report.get('pages') or 0))
    return runs


def merge(batches: List[Dict[str, ConfigRun]]) -> Dict[str, ConfigRun]:
    """Batches combined by configuration; ValueError if a document was
    scored twice for one configuration."""
    merged: Dict[str, ConfigRun] = {}
    for batch in batches:
        for config, run in batch.items():
            if config not in merged:
                merged[config] = ConfigRun(config, dict(run.scores),
                                           run.seconds, run.pages)
                continue
            into = merged[config]
            twice = sorted(set(into.scores) & set(run.scores))
            if twice:
                raise ValueError(
                    f'{config}: scored twice: {", ".join(twice)}')
            into.scores.update(run.scores)
            into.seconds = (None if into.seconds is None
                            or run.seconds is None
                            else into.seconds + run.seconds)
            into.pages += run.pages
    return merged


def shared_docs(runs: Dict[str, ConfigRun]) -> List[str]:
    """The documents every configuration scored, sorted."""
    if not runs:
        return []
    sets = [set(run.scores) for run in runs.values()]
    return sorted(set.intersection(*sets))


def _ratio(found: float, total: float) -> Optional[float]:
    return found / total if total else None


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def pool(scores: Dict[str, Dict[str, Any]],
         docs: List[str]) -> Dict[str, Optional[float]]:
    """Every measure over ``docs``, keyed ``<group>.<measure>``."""
    sums: Dict[str, List[float]] = {key: [0.0, 0.0] for key, _ in MEASURES}
    pairwise: List[float] = []
    precision: List[float] = []
    recall: List[float] = []

    def add(key: str, found: float, total: float) -> None:
        sums[key][0] += found
        sums[key][1] += total

    for doc in docs:
        s = scores[doc]
        for kind in HEADING_KINDS:
            h = s['headings'].get(kind)
            if h:
                add(f'headings.{kind}.as_heading', h['as_heading'],
                    h['total'])
                add(f'headings.{kind}.at_block_start',
                    h['at_block_start'], h['total'])
        for kind in ('all', 'taxon'):
            i = s['italics'][kind]
            add(f'italics.{kind}', i['found'], i['total'])
        r = s['reading_order']
        add('reading_order.found', r['found'], r['total'])
        pairwise.append(r['pairwise_order'])
        t = s['tables']
        add('tables.cells', t['cells_found'], t['cells_total'])
        c = s['captions']
        for kind in ('separate', 'merged', 'missing'):
            add(f'captions.{kind}', c[kind], c['total'])
        precision.append(s['words']['precision'])
        recall.append(s['words']['recall'])

    pooled = {key: _ratio(*sums[key]) for key, _ in MEASURES}
    pooled['reading_order.pairwise_order'] = _mean(pairwise)
    pooled['words.precision'] = _mean(precision)
    pooled['words.recall'] = _mean(recall)
    return pooled


def pages_per_min(run: ConfigRun) -> Optional[float]:
    """Pages per minute, or None when untimed."""
    if not run.seconds:
        return None
    return run.pages / run.seconds * 60


def summarize(runs: Dict[str, ConfigRun]) -> Dict[str, Any]:
    """``documents`` (the shared stems) and ``configs``: per
    configuration, ``measures`` (``pool``) and ``pages_per_min``."""
    docs = shared_docs(runs)
    return {'documents': docs,
            'configs': {config: {'measures': pool(run.scores, docs),
                                 'pages_per_min': pages_per_min(run)}
                        for config, run in runs.items()}}


def _order(configs: List[str]) -> List[str]:
    known = [c for c in CONFIGS if c in configs]
    return known + sorted(c for c in configs if c not in CONFIGS)


def _cell(value: Optional[float], places: int) -> str:
    return '–' if value is None else f'{value:.{places}f}'


def render_markdown(summary: Dict[str, Any]) -> str:
    """A markdown table: one row per measure, one column per
    configuration."""
    configs = _order(list(summary['configs']))
    n = len(summary['documents'])
    lines = [f'Compared on {n} document{"" if n == 1 else "s"} '
             'scored by every configuration.', '',
             '| Measure | ' + ' | '.join(configs) + ' |',
             '|---|' + '---|' * len(configs)]
    for key, label in MEASURES:
        cells = [_cell(summary['configs'][c]['measures'][key], 2)
                 for c in configs]
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    speeds = [_cell(summary['configs'][c]['pages_per_min'], 1)
              for c in configs]
    lines.append('| Pages/min (all documents run) | '
                 + ' | '.join(speeds) + ' |')
    return '\n'.join(lines) + '\n'


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Compare OCR bake-off configurations across '
                    'documents (Trello JnXFTlbK).')
    parser.add_argument('batches', nargs='+', type=Path,
                        help='batch directories written by '
                             'ocr_bakeoff_run.py')
    parser.add_argument('--format', choices=('markdown', 'json'),
                        default='markdown',
                        help='output format (default: markdown)')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Print the summary of the batches named on the command line."""
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    runs = merge([load_batch(b) for b in args.batches])
    summary = summarize(runs)
    if not summary['documents']:
        print('No document was scored by every configuration: '
              + ', '.join(sorted(runs)), file=sys.stderr)
        return 1
    if args.format == 'json':
        print(json.dumps(summary, indent=1))
    else:
        print(render_markdown(summary), end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
