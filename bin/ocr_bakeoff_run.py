#!/usr/bin/env python3
"""
Run OCR bake-off configurations over a manifest, then score them.

Trello JnXFTlbK (E6-1a-2).  Configurations:

* ``baseline``: today's ``article.txt`` (the manifest's ``text``),
  copied; nothing runs.
* ``docling``: ``bin/ocr_bakeoff_docling.py`` in the ``docling3.14``
  conda env.
* ``olmocr``: ``python -m olmocr.pipeline`` in the ``olmocr3.13`` env,
  with ``--markdown``, at its default temperature of 0.1.  It is not
  reproducible even at 0 with a seed, so each configuration is run
  twice to see the noise (operator, 2026-12-10).
* ``granite``: ``bin/ocr_bakeoff_granite.py`` (Granite Docling V2) in
  the ``docling3.14`` env.  Needs a GPU; takes no VRAM cap (about
  5 GiB).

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
  pages done (those of documents with output), pages per minute (of
  pages done, and only for a run that exited 0), the GPU clock and VRAM
  summary, the estimates at ``--expected-sm-clock`` (see
  ``gpu_clock.scale_metric``), the figure count and a sha256 per
  output, and the machine's power state (``power_state``: on the
  laptop, battery or Rapid Charge cap the GPU);
* ``scores.json``: ``ocr_bakeoff_score.score`` for each document with a
  TaxPub XML.

Raw outputs stay outside git (operator, 2026-11-30); ``run.json`` holds
the hashes and settings that go into git.

``--vram-limit-gib`` holds each tool to a VRAM budget (see
``vram_limit``), and ``--env-root`` runs the tools from plain venvs
named after the conda envs; ``bin/ocr_bakeoff_modal.py`` uses both to
run the bake-off on a Modal GPU.

Usage::

    ocr_bakeoff_run.py --manifest /data/skol/ocr-bakeoff/smoke/manifest.json \\
        --config baseline docling olmocr granite \\
        --runs-dir /data/skol/ocr-bakeoff/smoke/runs
"""

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from env_config import common_parser, get_env_config
from gpu_clock import ClockSummary, GpuSampler, max_sm_clock, scale_metric
from ocr_bakeoff_docling import pipeline_settings
from ocr_bakeoff_figures import figure_count
from ocr_bakeoff_granite import granite_settings
from ocr_bakeoff_manifest import Entry, load_manifest
from ocr_bakeoff_score import (
    load_taxpub_truth, parse_markdown, parse_plain_text, score)
from power_state import power_state
from vram_limit import limit_exceeded, total_vram_mib, vram_fraction

CONFIGS = ('baseline', 'docling', 'olmocr', 'granite')
DOCLING_ENV = 'docling3.14'
OLMOCR_ENV = 'olmocr3.13'
OLMOCR_SETTINGS: Dict[str, Any] = {
    'model': 'allenai/olmOCR-2-7B-1025-FP8',
    'gpu_memory_utilization': 0.85,
    'markdown': True,
    # olmOCR's default, recorded but not passed: the PyPI olmOCR on
    # Modal has no --temperature.
    'temperature': 0.1,
}


def batch_dir(runs_dir: Path, started: datetime) -> Path:
    """Create and return ``runs_dir / <started as %Y%m%dT%H%M%S>``,
    adding ``-2``, ``-3`` ... when that directory already exists."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    name = started.strftime('%Y%m%dT%H%M%S')
    suffix = 1
    while True:
        path = runs_dir / (name if suffix == 1 else f'{name}-{suffix}')
        try:
            path.mkdir()
            return path
        except FileExistsError:
            suffix += 1


def page_count(pdf: Path) -> int:
    """The number of pages in ``pdf`` (PyMuPDF)."""
    import pymupdf
    with pymupdf.open(str(pdf)) as doc:
        return int(doc.page_count)


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


# The env each tool runs in.
TOOL_ENVS = {'docling': DOCLING_ENV, 'olmocr': OLMOCR_ENV,
             'granite': DOCLING_ENV}
# Our own scripts, which import skol_share (repo root) and bin/ modules.
OUR_SCRIPTS = ('docling', 'granite')
BIN = Path(__file__).resolve().parent
REPO = BIN.parent


def tool_env(config: str, env_root: Optional[Path],
             environ: Optional[Mapping[str, str]] = None,
             ) -> Optional[Dict[str, str]]:
    """The tool's environment: ``environ`` (default os.environ), with

    * for our own scripts (Docling, Granite), the repo root and then
      ``bin/`` first on ``PYTHONPATH``, since neither is installed in
      the tool envs;
    * given ``env_root``, ``env_root / <env> / bin`` first on ``PATH``
      and ``VIRTUAL_ENV`` set, as activating the venv would (olmOCR
      starts its ``vllm`` server from ``PATH``).

    None, meaning inherit, when neither applies: the baseline, or
    olmOCR without ``env_root`` (``conda run`` sets ``PATH``)."""
    if config == 'baseline':
        return None
    if config not in TOOL_ENVS:
        raise ValueError(
            f'unknown configuration {config!r}; one of {CONFIGS}')
    if env_root is None and config not in OUR_SCRIPTS:
        return None
    env = dict(os.environ if environ is None else environ)
    if config in OUR_SCRIPTS:
        paths = [str(REPO), str(BIN)]
        if env.get('PYTHONPATH'):
            paths.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(paths)
    if env_root is not None:
        venv = Path(env_root) / TOOL_ENVS[config]
        path = env.get('PATH')
        env['PATH'] = f'{venv}/bin:{path}' if path else f'{venv}/bin'
        env['VIRTUAL_ENV'] = str(venv)
    return env


def tool_command(config: str, manifest: Path, entries: List[Entry],
                 out_dir: Path, env_root: Optional[Path] = None,
                 vram_limit_gib: Optional[float] = None,
                 total_vram_mib: Optional[float] = None,
                 ) -> Optional[List[str]]:
    """The subprocess command line for ``config``; None for the
    baseline, which runs nothing.  olmOCR's workspace is
    ``out_dir / 'workspace'``.

    A tool runs in its conda env, or, given ``env_root``, with
    ``env_root / <env> / bin / python`` (the Modal image's venvs).
    ``vram_limit_gib`` caps the tool's VRAM: Docling gets
    ``--vram-limit-gib``, olmOCR a ``--gpu-memory-utilization`` of
    ``vram_fraction(vram_limit_gib, total_vram_mib)`` (both needed).
    Granite gets no cap: it uses about 5 GiB.
    """
    if config == 'baseline':
        return None
    if config not in CONFIGS:
        raise ValueError(
            f'unknown configuration {config!r}; one of {CONFIGS}')

    def python(env: str) -> List[str]:
        if env_root is not None:
            return [str(Path(env_root) / env / 'bin' / 'python')]
        return ['conda', 'run', '-n', env, '--no-capture-output', 'python']

    if config == 'docling':
        script = Path(__file__).resolve().parent / 'ocr_bakeoff_docling.py'
        command = [*python(DOCLING_ENV), str(script),
                   '--manifest', str(manifest), '--out-dir', str(out_dir)]
        if vram_limit_gib:
            command += ['--vram-limit-gib', str(float(vram_limit_gib))]
        return command
    if config == 'granite':
        script = Path(__file__).resolve().parent / 'ocr_bakeoff_granite.py'
        return [*python(DOCLING_ENV), str(script),
                '--manifest', str(manifest), '--out-dir', str(out_dir)]
    utilization = _olmocr_utilization(vram_limit_gib, total_vram_mib)
    return [*python(OLMOCR_ENV), '-m', 'olmocr.pipeline',
            str(out_dir / 'workspace'), '--markdown',
            '--model', OLMOCR_SETTINGS['model'],
            '--gpu-memory-utilization', str(utilization),
            '--pdfs', *[str(e.pdf) for e in entries]]


def _olmocr_utilization(vram_limit_gib: Optional[float],
                        total_vram_mib: Optional[float]) -> float:
    """vLLM's ``--gpu-memory-utilization``: the default, or the limit as
    a fraction of the GPU (rounded down to 4 places, so never over).
    ValueError for a limit without the GPU's total."""
    if not vram_limit_gib:
        return float(OLMOCR_SETTINGS['gpu_memory_utilization'])
    if not total_vram_mib:
        raise ValueError('a VRAM limit needs the GPU total (MiB)')
    fraction = vram_fraction(vram_limit_gib, total_vram_mib)
    return int(fraction * 10000) / 10000


def _output_name(config: str, stem: str) -> str:
    """The file a configuration's output for ``stem`` is collected to."""
    return f'{stem}.txt' if config == 'baseline' else f'{stem}.md'


def collect_outputs(config: str, entries: List[Entry],
                    out_dir: Path) -> Dict[str, Path]:
    """Put each document's output at ``out_dir / <stem>.md`` (``.txt``
    for the baseline) and return those paths by stem.

    Docling and Granite write there already; olmOCR's markdown is copied out of its
    workspace; the baseline's ``text`` is copied.  A document with no
    output is left out.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Path] = {}
    markdown_dir = out_dir / 'workspace' / 'markdown'
    for entry in entries:
        target = out_dir / _output_name(config, entry.stem)
        if config == 'baseline':
            if entry.text is None or not entry.text.is_file():
                continue
            shutil.copyfile(entry.text, target)
        elif config == 'olmocr':
            found = sorted(markdown_dir.rglob(f'{entry.stem}.md'))
            if not found:
                continue
            shutil.copyfile(found[0], target)
        elif not target.is_file():
            continue
        outputs[entry.stem] = target
    return outputs


def _settings(config: str,
              olmocr_utilization: Optional[float] = None,
              entries: Optional[List[Entry]] = None) -> Dict[str, Any]:
    """What run.json records about how ``config`` was run;
    ``olmocr_utilization`` replaces olmOCR's default
    ``gpu_memory_utilization``.  Docling's adds ``scan_languages``,
    the Tesseract languages of each scan in ``entries``."""
    if config == 'docling':
        return {'digital': pipeline_settings(False),
                'scan': pipeline_settings(True),
                'scan_languages': {
                    e.stem: pipeline_settings(True, e.languages)['languages']
                    for e in entries or [] if e.scan}}
    if config == 'olmocr':
        settings = dict(OLMOCR_SETTINGS)
        if olmocr_utilization is not None:
            settings['gpu_memory_utilization'] = olmocr_utilization
        return settings
    if config == 'granite':
        granite: Dict[str, Any] = granite_settings()
        return granite
    return {}


def run_config(config: str, manifest: Path, entries: List[Entry],
               out_dir: Path, expected_sm_mhz: Optional[float],
               run: Optional[Callable[..., Any]] = None,
               sampler: Optional[Callable[[Path], Any]] = None,
               now: Optional[Callable[[], float]] = None,
               env_root: Optional[Path] = None,
               vram_limit_gib: Optional[float] = None,
               total_vram_mib: Optional[float] = None,
               power: Optional[Callable[[], Dict[str, Any]]] = None,
               ) -> Dict[str, Any]:
    """Run ``config`` and return the run.json report.

    ``env_root``, ``vram_limit_gib`` and ``total_vram_mib`` are passed
    to ``tool_command``.  The report adds ``vram_limit_gib`` and
    ``vram_limit_exceeded`` (``vram_limit.limit_exceeded`` of the
    sampled peak).

    ``run`` (default subprocess.run), ``sampler`` (default GpuSampler,
    given the gpu.csv path), ``now`` (default time.time) and ``power``
    (default ``power_state``) are replaceable for tests.  The baseline
    is not sampled and has no timing.

    Speed counts only the pages of documents with output
    (``pages_done``), and is None when the tool did not exit 0 or
    produced nothing; ``seconds`` is kept either way.  The estimates
    are None without a speed, when no GPU sample was busy, or when
    ``expected_sm_mhz`` is None.  Report keys: ``config``,
    ``settings``, ``power``, ``returncode``, ``seconds``, ``pages``,
    ``pages_done``, ``pages_per_min``, ``gpu`` (the summary),
    ``expected_sm_mhz``, ``est_pages_per_min``, ``est_seconds``,
    ``outputs`` (stem -> sha256), ``figures`` (stem -> count, None
    without a figure index) and ``missing`` (stems with no output).
    """
    run = run or subprocess.run
    sampler = sampler or GpuSampler
    now = now or time.time
    power = power or power_state
    out_dir.mkdir(parents=True, exist_ok=True)
    utilization = (_olmocr_utilization(vram_limit_gib, total_vram_mib)
                   if config == 'olmocr' and vram_limit_gib else None)
    pages = {e.stem: page_count(e.pdf) for e in entries}
    report: Dict[str, Any] = {
        'config': config,
        'settings': _settings(config, utilization, entries),
        'power': power(), 'returncode': 0,
        'seconds': None, 'pages': sum(pages.values()), 'pages_done': 0,
        'pages_per_min': None, 'gpu': None,
        'expected_sm_mhz': expected_sm_mhz, 'est_pages_per_min': None,
        'est_seconds': None, 'vram_limit_gib': vram_limit_gib or None,
        'vram_limit_exceeded': None}
    command = tool_command(config, manifest, entries, out_dir, env_root,
                           vram_limit_gib, total_vram_mib)
    if command is not None:
        with open(out_dir / 'tool.log', 'wb') as log:
            with sampler(out_dir / 'gpu.csv') as gpu:
                started = now()
                done = run(command, stdout=log, stderr=subprocess.STDOUT,
                           env=tool_env(config, env_root))
                seconds = now() - started
        summary = gpu.summary()
        report['returncode'] = done.returncode
        report['seconds'] = seconds
        report['gpu'] = summary_dict(summary)
        report['vram_limit_exceeded'] = limit_exceeded(
            summary.peak_vram_mib, vram_limit_gib)
    outputs = collect_outputs(config, entries, out_dir)
    report['pages_done'] = sum(pages[stem] for stem in outputs)
    if (command is not None and report['returncode'] == 0
            and report['pages_done'] and report['seconds']):
        seconds = report['seconds']
        report['pages_per_min'] = report['pages_done'] * 60 / seconds
        mean = report['gpu']['mean_sm_mhz']
        if expected_sm_mhz and mean:
            report['est_seconds'] = scale_metric(
                seconds, mean, expected_sm_mhz, False)
            report['est_pages_per_min'] = scale_metric(
                report['pages_per_min'], mean, expected_sm_mhz, True)
    report['outputs'] = {stem: sha256(path) for stem, path in outputs.items()}
    report['figures'] = {e.stem: figure_count(out_dir, e.stem)
                         for e in entries}
    report['missing'] = [e.stem for e in entries if e.stem not in outputs]
    return report


def summary_dict(summary: ClockSummary) -> Dict[str, Any]:
    """A ``ClockSummary`` as a JSON-ready dict."""
    return dataclasses.asdict(summary)


def score_outputs(config: str, entries: List[Entry],
                  outputs: Dict[str, Path]) -> Dict[str, Any]:
    """Score each output whose entry has a TaxPub XML.  The baseline is
    read as plain text, the others as markdown."""
    scores: Dict[str, Any] = {}
    for entry in entries:
        if entry.xml is None or entry.stem not in outputs:
            continue
        truth = load_taxpub_truth(entry.xml.read_bytes())
        text = outputs[entry.stem].read_text(encoding='utf-8',
                                             errors='replace')
        parsed = (parse_plain_text(text) if config == 'baseline'
                  else parse_markdown(text))
        scores[entry.stem] = score(truth, parsed)
    return scores


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Run OCR bake-off configurations and score them '
                    '(Trello JnXFTlbK).')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--config', required=True, nargs='+',
                        choices=CONFIGS)
    parser.add_argument('--runs-dir', required=True, type=Path,
                        help='a new <start time> directory is made here')
    parser.add_argument('--expected-sm-clock', type=float, default=None,
                        help='MHz to scale speed to (default: the GPU '
                             'rated maximum, clocks.max.sm)')
    parser.add_argument('--env-root', type=Path, default=None,
                        help='run each tool with <env-root>/<env>/bin/'
                             'python instead of conda run (Modal image)')
    parser.add_argument('--vram-limit-gib', type=float, default=None,
                        help='cap each tool at this much VRAM (GiB; '
                             'default no cap)')
    return parser


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')


def main(argv: Optional[List[str]] = None) -> int:
    """Run each ``--config`` into a new batch directory: ``run.json``
    (the report plus ``manifest``) and ``scores.json`` per
    configuration, ``batch.json`` for the set; 0 unless a tool failed.

    ``--expected-sm-clock`` defaults to the GPU's rated maximum
    (``gpu_clock.max_sm_clock``); the baseline needs no clock, so it
    asks nvidia-smi nothing.  ``--vram-limit-gib`` asks nvidia-smi for
    the GPU's total, which olmOCR's fraction needs.
    """
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    entries = load_manifest(args.manifest)
    started = datetime.now().astimezone()
    batch = batch_dir(args.runs_dir, started)
    expected = args.expected_sm_clock
    uses_gpu = any(c != 'baseline' for c in args.config)
    if expected is None and uses_gpu:
        expected = max_sm_clock()
    limit = args.vram_limit_gib or None
    total = total_vram_mib() if limit and uses_gpu else None
    info: Dict[str, Any] = {
        'started': started.isoformat(), 'manifest': str(args.manifest),
        'configs': list(args.config), 'expected_sm_mhz': expected,
        'vram_limit_gib': limit, 'vram_total_mib': total,
        'returncodes': {}}
    _write_json(batch / 'batch.json', info)
    for config in args.config:
        out_dir = batch / config
        out_dir.mkdir()
        report = run_config(config, args.manifest, entries, out_dir,
                            expected, env_root=args.env_root,
                            vram_limit_gib=limit, total_vram_mib=total)
        report['manifest'] = str(args.manifest)
        _write_json(out_dir / 'run.json', report)
        outputs = {stem: out_dir / _output_name(config, stem)
                   for stem in report['outputs']}
        _write_json(out_dir / 'scores.json',
                    score_outputs(config, entries, outputs))
        info['returncodes'][config] = report['returncode']
        _write_json(batch / 'batch.json', info)
        print(f'{config}: returncode {report["returncode"]}, '
              f'{len(report["outputs"])} outputs, missing '
              f'{report["missing"]} -> {out_dir}', flush=True)
    return 0 if all(rc == 0 for rc in info['returncodes'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
