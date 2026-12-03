#!/usr/bin/env python3
"""
Run the OCR bake-off on a Modal GPU instead of a local one.

Trello JnXFTlbK.  The bake-off machine's GPU is away; this runs
``bin/ocr_bakeoff_run.py``, unchanged in what it measures, inside a
Modal container with an L40S (by default), and brings the batch
directory back to ``--runs-dir``.  Steps:

1. Upload the manifest and the files it names (PDFs, TaxPub XML,
   baseline text) to the ``skol-ocr-bakeoff`` Modal Volume, under
   ``inputs/<name>/`` with the manifest directory's layout.
2. Start one GPU container from an image holding the runner (the
   driver, Python 3.14 with PyMuPDF) and one virtual environment per
   tool under ``/opt/envs``, named after the runner's conda envs
   (``docling3.14``, ``olmocr3.13``).  The runner is given
   ``--env-root /opt/envs`` so it calls those instead of ``conda run``.
3. The runner writes its batch to ``runs/<name>/<start time>/`` on the
   Volume, timing and sampling nvidia-smi as it does locally.
4. Download each new batch to ``--runs-dir/<start time>/``.

Model weights (Hugging Face, Docling's models, vLLM's compile cache)
are kept on a second Volume, ``skol-ocr-bakeoff-cache``, so they are
fetched once.

VRAM: Modal rents whole GPUs and has no VRAM limit, so the cap is set in
the tools (``--vram-limit-gib``, default 22, 0 for none; see
``vram_limit``).  A run whose nvidia-smi peak went over is flagged in
its run.json (``vram_limit_exceeded``).

Speed figures are the L40S's, not the bake-off machine's; the
runner's ``--expected-sm-clock`` defaults to the L40S's rated maximum.

Modal is imported only when a run starts, so the module can be imported
(and tested) without it.  Needs a Modal token (``modal token new``,
kept in ``~/.modal.toml``, never in git).

See docs/ocr_bakeoff_modal.md.  Usage::

    PYTHONPATH=.:bin python bin/ocr_bakeoff_modal.py \\
        --manifest /data/skol/ocr-bakeoff/smoke/manifest.json \\
        --config baseline docling olmocr \\
        --runs-dir /data/skol/ocr-bakeoff/smoke/runs
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from env_config import common_parser, get_env_config
from ocr_bakeoff_manifest import Entry, load_manifest
from ocr_bakeoff_run import CONFIGS, DOCLING_ENV, OLMOCR_ENV

APP_NAME = 'skol-ocr-bakeoff'
DATA_VOLUME = 'skol-ocr-bakeoff'
CACHE_VOLUME = 'skol-ocr-bakeoff-cache'
DATA_MOUNT = '/data'
CACHE_MOUNT = '/cache'
INPUTS = 'inputs'
RUNS = 'runs'
REMOTE_REPO = '/root/skol'
ENV_ROOT = '/opt/envs'
DRIVER_PYTHON = '3.14'
DEFAULT_GPU = 'L40S'
DEFAULT_VRAM_LIMIT_GIB = 22.0
DEFAULT_TIMEOUT_MINUTES = 180
# CPU cores reserved for the container: Tesseract (Docling's scans) runs
# on the CPU.  Also the OMP_NUM_THREADS the tools are given.
DEFAULT_CPU = 8.0
# Written into a batch directory when the runner has finished; a batch
# without it is still running, or was stopped before it finished.
DONE_FILE = 'modal_done.json'
# What the runner imports, relative to the repository root.
REPO_DIRS = ('bin', 'treatments_to_structured')
REPO_FILES = ('skol_share.py',)
# Not shipped to the container (dockerignore patterns: '*' stays at the
# top of the directory, '**' reaches below it).
UPLOAD_IGNORE = ('*_test.py', '**/*_test.py', '**/__pycache__', '**/*.pyc')
# Tesseract with every language Docling's scans use; poppler and the fonts
# olmOCR's README asks for; GL and GLib for OpenCV.
APT_PACKAGES = ('tesseract-ocr', 'tesseract-ocr-eng', 'tesseract-ocr-lat',
                'tesseract-ocr-fra', 'tesseract-ocr-deu', 'libtesseract-dev',
                'poppler-utils', 'fonts-crosextra-caladea', 'fonts-crosextra-carlito',
                'gsfonts', 'lcdf-typetools', 'libgl1', 'libglib2.0-0')
DRIVER_PACKAGES = ('pymupdf', 'uv')
# Debian's Tesseract 5 language data.
TESSDATA = '/usr/share/tesseract-ocr/5/tessdata'
REPO = Path(__file__).resolve().parent.parent
# modal.volume.FileEntryType.FILE
VOLUME_FILE = 1


@dataclass(frozen=True)
class EnvSpec:
    """One tool's virtual environment in the image."""
    name: str
    python: str
    packages: Tuple[str, ...]
    extra_index_urls: Tuple[str, ...] = ()


# Floors, so a resolver that cannot meet them fails the build instead of
# backtracking to an old release (uv once fell back to olmOCR 0.1.58,
# from before vLLM, when PyTorch's index shadowed PyPI's vllm).  PyPI's
# torch wheels are built for CUDA 12.8, so no extra index is needed.
ENVS = (
    EnvSpec(DOCLING_ENV, '3.14',
            ('docling>=2.156', 'tesserocr', 'transformers>=5.23',
             'pypdfium2')),
    EnvSpec(OLMOCR_ENV, '3.13', ('olmocr[gpu]>=0.4.27',)),
)

# The remote function: runner argv and remote runs directory in, the
# runner's return code and new batch names out.
RemoteRun = Callable[[List[str], str], Dict[str, Any]]


def env_commands(envs: Sequence[EnvSpec] = ENVS) -> List[str]:
    """Shell commands that build each tool's venv under ``ENV_ROOT``
    with uv (``uv venv`` then ``uv pip install``)."""
    commands: List[str] = []
    for env in envs:
        root = f'{ENV_ROOT}/{env.name}'
        commands.append(shlex.join(['uv', 'venv', '--python', env.python,
                                    root]))
        extra: List[str] = []
        for url in env.extra_index_urls:
            extra += ['--extra-index-url', url]
        commands.append(shlex.join(['uv', 'pip', 'install', '--python',
                                    f'{root}/bin/python', *extra,
                                    *env.packages]))
    return commands


def build_image(modal: Any, repo: Path) -> Any:
    """The container image: apt packages, the driver's packages, the
    tool venvs, cache locations and ``PYTHONPATH``, and the runner's
    source from ``repo`` (tests left out)."""
    image = (modal.Image.debian_slim(python_version=DRIVER_PYTHON)
             .apt_install(*APT_PACKAGES)
             .pip_install(*DRIVER_PACKAGES)
             .run_commands(*env_commands())
             # No XDG_CACHE_HOME: Modal's own build step runs uv, which
             # would fill CACHE_MOUNT, and a Volume will not mount on a
             # non-empty path.
             .env({'HF_HOME': f'{CACHE_MOUNT}/huggingface',
                   'VLLM_CACHE_ROOT': f'{CACHE_MOUNT}/vllm',
                   'TESSDATA_PREFIX': TESSDATA,
                   'PYTHONUNBUFFERED': '1',
                   'PYTHONPATH': f'{REMOTE_REPO}:{REMOTE_REPO}/bin'}))
    # Local files last: Modal adds them at container start, so editing
    # the source does not rebuild the layers above.
    for directory in REPO_DIRS:
        image = image.add_local_dir(repo / directory,
                                    f'{REMOTE_REPO}/{directory}',
                                    ignore=list(UPLOAD_IGNORE))
    for name in REPO_FILES:
        image = image.add_local_file(repo / name, f'{REMOTE_REPO}/{name}')
    return image


def upload_plan(manifest: Path,
                entries: List[Entry]) -> List[Tuple[Path, str]]:
    """Every file to upload, as (local path, path relative to the
    manifest's directory): the manifest, then each entry's PDF, XML and
    text.  Raises ValueError for a file outside that directory (the
    remote copy keeps the layout)."""
    base = manifest.resolve().parent
    files: List[Path] = [manifest]
    for entry in entries:
        files += [p for p in (entry.pdf, entry.xml, entry.text)
                  if p is not None]
    plan: List[Tuple[Path, str]] = []
    seen: Set[str] = set()
    for path in files:
        try:
            relative = path.resolve().relative_to(base).as_posix()
        except ValueError:
            raise ValueError(f'{path} is outside the manifest directory '
                             f'{base}') from None
        if relative not in seen:
            seen.add(relative)
            plan.append((path, relative))
    return plan


def upload(volume: Any, plan: List[Tuple[Path, str]], name: str) -> int:
    """Put ``plan``'s files on ``volume`` under ``inputs/<name>/``,
    replacing older copies; return how many."""
    with volume.batch_upload(force=True) as batch:
        for local, relative in plan:
            batch.put_file(str(local), f'/{INPUTS}/{name}/{relative}')
    return len(plan)


def runner_argv(name: str, manifest_name: str, configs: Sequence[str],
                vram_limit_gib: Optional[float],
                expected_sm_clock: Optional[float]) -> List[str]:
    """``ocr_bakeoff_run.py``'s arguments inside the container.  A
    ``vram_limit_gib`` of None or 0 means no limit."""
    argv = ['--manifest', f'{DATA_MOUNT}/{INPUTS}/{name}/{manifest_name}',
            '--config', *configs,
            '--runs-dir', f'{DATA_MOUNT}/{RUNS}/{name}',
            '--env-root', ENV_ROOT]
    if vram_limit_gib:
        argv += ['--vram-limit-gib', str(float(vram_limit_gib))]
    if expected_sm_clock is not None:
        argv += ['--expected-sm-clock', str(float(expected_sm_clock))]
    return argv


def new_batches(before: Set[str], after: Set[str]) -> List[str]:
    """The batch directories the run made, sorted."""
    return sorted(after - before)


def remote_run(argv: List[str], runs_dir: str,
               threads: Optional[int] = None,
               run: Optional[Callable[..., Any]] = None,
               python: Optional[str] = None) -> Dict[str, Any]:
    """In the container: run ``ocr_bakeoff_run.py argv`` and return
    ``returncode`` and ``batches`` (the new directories in
    ``runs_dir``), each marked finished with ``DONE_FILE``.  ``threads``
    sets the runner's ``OMP_NUM_THREADS``; without it the runner inherits
    the environment.  ``run`` (default subprocess.run) and ``python``
    (default sys.executable) are replaceable for tests."""
    runs = Path(runs_dir)

    def listing() -> Set[str]:
        if not runs.is_dir():
            return set()
        return {path.name for path in runs.iterdir() if path.is_dir()}

    before = listing()
    env: Optional[Dict[str, str]] = None
    if threads is not None:
        env = {**os.environ, 'OMP_NUM_THREADS': str(threads)}
    done = (run or subprocess.run)(
        [python or sys.executable, f'{REMOTE_REPO}/bin/ocr_bakeoff_run.py',
         *argv], env=env)
    batches = new_batches(before, listing())
    for batch in batches:
        (runs / batch / DONE_FILE).write_text(
            json.dumps({'returncode': done.returncode}) + '\n')
    return {'returncode': done.returncode, 'batches': batches}


def build_app(modal: Any, image: Any, data: Any, cache: Any, gpu: str,
              timeout_minutes: int,
              cpu: float = DEFAULT_CPU) -> Tuple[Any, Any]:
    """The Modal app and its GPU function (``remote_run``, then the
    Volumes committed), with ``data`` at ``DATA_MOUNT`` and ``cache`` at
    ``CACHE_MOUNT``, ``cpu`` cores reserved and as many threads given
    to the tools."""
    app = modal.App(APP_NAME, image=image)

    # serialized: the function travels with the call, so the container
    # need not import this module.  Local and remote Python must match
    # (DRIVER_PYTHON).
    @app.function(image=image, gpu=gpu, timeout=timeout_minutes * 60,
                  volumes={DATA_MOUNT: data, CACHE_MOUNT: cache},
                  cpu=cpu, serialized=True)
    def run_bakeoff(argv: List[str], runs_dir: str) -> Dict[str, Any]:
        result = remote_run(argv, runs_dir, threads=max(1, int(cpu)))
        data.commit()
        cache.commit()
        return result

    return app, run_bakeoff


def download_tree(volume: Any, prefix: str, local_dir: Path) -> List[Path]:
    """Copy every file under ``prefix`` on ``volume`` to the same
    relative path in ``local_dir``; return the local paths.  Raises
    ValueError for a path that would land outside ``local_dir``."""
    prefix = prefix.strip('/')
    paths: List[Path] = []
    for entry in volume.listdir(prefix, recursive=True):
        if entry.type != VOLUME_FILE:
            continue
        remote = entry.path.lstrip('/')
        if not remote.startswith(prefix + '/'):
            continue
        relative = PurePosixPath(remote[len(prefix) + 1:])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'{remote} would land outside {local_dir}')
        target = local_dir.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'wb') as f:
            volume.read_file_into_fileobj(remote, f)
        paths.append(target)
    return paths


def fetch_finished(volume: Any, name: str,
                   runs_dir: Path) -> Dict[str, List[str]]:
    """Download every finished batch of run ``name`` (one with
    ``DONE_FILE``) that ``runs_dir`` does not hold yet.  Returns the
    batch names, sorted, under ``downloaded``, ``present`` (already
    local) and ``unfinished`` (no ``DONE_FILE`` on the Volume)."""
    prefix = f'{RUNS}/{name}'
    result: Dict[str, List[str]] = {'downloaded': [], 'present': [],
                                    'unfinished': []}
    try:
        entries = volume.listdir(prefix)
    except Exception as error:
        # modal.exception.NotFoundError: nothing has run under this name.
        if type(error).__name__ != 'NotFoundError':
            raise
        return result
    batches = sorted(PurePosixPath(entry.path).name for entry in entries
                     if entry.type != VOLUME_FILE)
    for batch in batches:
        remote = f'{prefix}/{batch}'
        children = {PurePosixPath(entry.path).name
                    for entry in volume.listdir(remote)}
        if DONE_FILE not in children:
            result['unfinished'].append(batch)
        elif (runs_dir / batch / DONE_FILE).exists():
            result['present'].append(batch)
        else:
            download_tree(volume, remote, runs_dir / batch)
            result['downloaded'].append(batch)
    return result


def report_fetch(fetched: Dict[str, List[str]], runs_dir: Path) -> int:
    """Print what ``fetch_finished`` did; return the number of
    downloaded batches whose runner failed."""
    failed = 0
    for batch in fetched['downloaded']:
        done = json.loads((runs_dir / batch / DONE_FILE).read_text())
        print(f'{batch}: downloaded to {runs_dir / batch} '
              f'(runner returncode {done["returncode"]})', flush=True)
        failed += done['returncode'] != 0
    for batch in fetched['present']:
        print(f'{batch}: already in {runs_dir}', flush=True)
    for batch in fetched['unfinished']:
        print(f'{batch}: unfinished (still running, or stopped before '
              'it finished)', flush=True)
    return failed


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Run the OCR bake-off on a Modal GPU '
                    '(Trello JnXFTlbK).')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--config', nargs='+', choices=CONFIGS,
                        help='configurations to run (required unless '
                             '--fetch)')
    parser.add_argument('--runs-dir', required=True, type=Path,
                        help='each new batch is downloaded to '
                             '<runs-dir>/<start time>/')
    parser.add_argument('--name', default=None,
                        help="the run's folder on the Volume (default: "
                             "the manifest directory's name)")
    parser.add_argument('--gpu', default=DEFAULT_GPU,
                        help=f'Modal GPU type (default {DEFAULT_GPU})')
    parser.add_argument('--vram-limit-gib', type=float,
                        default=DEFAULT_VRAM_LIMIT_GIB,
                        help='cap each tool at this much VRAM (default '
                             f'{DEFAULT_VRAM_LIMIT_GIB:g}; 0 for none)')
    parser.add_argument('--expected-sm-clock', type=float, default=None,
                        help='MHz to scale speed to (default: the '
                             "remote GPU's rated maximum)")
    parser.add_argument('--timeout-minutes', type=int,
                        default=DEFAULT_TIMEOUT_MINUTES,
                        help='stop the GPU container after this long '
                             f'(default {DEFAULT_TIMEOUT_MINUTES})')
    parser.add_argument('--cpu', type=float, default=DEFAULT_CPU,
                        help='CPU cores to reserve, and OMP_NUM_THREADS '
                             f'for the tools (default {DEFAULT_CPU:g})')
    parser.add_argument('--detach', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='keep the run going if this client '
                             'disconnects (default on); collect it later '
                             'with --fetch')
    parser.add_argument('--fetch', action='store_true',
                        help='run nothing: download finished batches not '
                             'yet in --runs-dir')
    return parser


def main(argv: Optional[List[str]] = None, modal: Any = None) -> int:
    """Upload, run on Modal, download; 0 unless the runner failed.
    With ``--fetch``, only download finished batches; 0 unless one of
    them failed.  ``modal`` replaces the ``modal`` package, for
    tests."""
    parser = build_parser()
    args = parser.parse_args(argv)
    get_env_config(cli_args=args)
    if not args.fetch and not args.config:
        parser.error('--config is required unless --fetch is given')
    name = args.name or args.manifest.resolve().parent.name
    if modal is None:
        import modal as modal_package
        modal = modal_package
    data = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
    if args.fetch:
        fetched = fetch_finished(data, name, args.runs_dir)
        return 1 if report_fetch(fetched, args.runs_dir) else 0
    entries = load_manifest(args.manifest)
    plan = upload_plan(args.manifest, entries)
    cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
    print(f'uploading {len(plan)} files to {DATA_VOLUME}:/{INPUTS}/{name}',
          flush=True)
    upload(data, plan, name)
    app, function = build_app(modal, build_image(modal, REPO), data, cache,
                              args.gpu, args.timeout_minutes,
                              cpu=args.cpu)
    remote_argv = runner_argv(name, args.manifest.name, args.config,
                              args.vram_limit_gib or None,
                              args.expected_sm_clock)
    with modal.enable_output():
        with app.run(detach=args.detach):
            call = function.spawn(remote_argv, f'{DATA_MOUNT}/{RUNS}/{name}')
            if args.detach:
                print(f'call {call.object_id}: if this client disconnects '
                      'the run goes on; collect it with the same command '
                      'and --fetch (stop it with modal app stop)',
                      flush=True)
            result = call.get()
    report_fetch(fetch_finished(data, name, args.runs_dir), args.runs_dir)
    print(f'runner returncode {result["returncode"]}', flush=True)
    return 0 if result['returncode'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
