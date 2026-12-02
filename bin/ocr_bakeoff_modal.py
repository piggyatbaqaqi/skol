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

Usage::

    ocr_bakeoff_modal.py --manifest /data/skol/ocr-bakeoff/smoke/manifest.json \\
        --config baseline docling olmocr \\
        --runs-dir /data/skol/ocr-bakeoff/smoke/runs
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Skeleton: main and build_parser will use these.
from env_config import common_parser, get_env_config  # noqa: F401
from ocr_bakeoff_manifest import Entry, load_manifest  # noqa: F401
from ocr_bakeoff_run import CONFIGS, DOCLING_ENV, OLMOCR_ENV  # noqa: F401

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
# What the runner imports, relative to the repository root.
REPO_DIRS = ('bin', 'treatments_to_structured')
REPO_FILES = ('skol_share.py',)
# Not shipped to the container.
UPLOAD_IGNORE = ('*_test.py', '__pycache__', '*.pyc')
# Tesseract (eng + lat) for Docling's scans; poppler and the fonts
# olmOCR's README asks for; GL and GLib for OpenCV.
APT_PACKAGES = ('tesseract-ocr', 'tesseract-ocr-eng', 'tesseract-ocr-lat',
                'libtesseract-dev', 'poppler-utils',
                'fonts-crosextra-caladea', 'fonts-crosextra-carlito',
                'gsfonts', 'lcdf-typetools', 'libgl1', 'libglib2.0-0')
DRIVER_PACKAGES = ('pymupdf', 'uv')


@dataclass(frozen=True)
class EnvSpec:
    """One tool's virtual environment in the image."""
    name: str
    python: str
    packages: Tuple[str, ...]
    extra_index_urls: Tuple[str, ...] = ()


ENVS = (
    EnvSpec(DOCLING_ENV, '3.14',
            ('docling', 'tesserocr', 'transformers>=5.23', 'pypdfium2')),
    EnvSpec(OLMOCR_ENV, '3.13', ('olmocr[gpu]',),
            ('https://download.pytorch.org/whl/cu128',)),
)

# The remote function: runner argv and remote runs directory in, the
# runner's return code and new batch names out.
RemoteRun = Callable[[List[str], str], Dict[str, Any]]


def env_commands(envs: Sequence[EnvSpec] = ENVS) -> List[str]:
    """Shell commands that build each tool's venv under ``ENV_ROOT``
    with uv (``uv venv`` then ``uv pip install``)."""
    raise NotImplementedError


def build_image(modal: Any, repo: Path) -> Any:
    """The container image: apt packages, the driver's packages, the
    tool venvs, cache locations and ``PYTHONPATH``, and the runner's
    source from ``repo`` (tests left out)."""
    raise NotImplementedError


def upload_plan(manifest: Path,
                entries: List[Entry]) -> List[Tuple[Path, str]]:
    """Every file to upload, as (local path, path relative to the
    manifest's directory): the manifest, then each entry's PDF, XML and
    text.  Raises ValueError for a file outside that directory (the
    remote copy keeps the layout)."""
    raise NotImplementedError


def upload(volume: Any, plan: List[Tuple[Path, str]], name: str) -> int:
    """Put ``plan``'s files on ``volume`` under ``inputs/<name>/``,
    replacing older copies; return how many."""
    raise NotImplementedError


def runner_argv(name: str, manifest_name: str, configs: Sequence[str],
                vram_limit_gib: Optional[float],
                expected_sm_clock: Optional[float]) -> List[str]:
    """``ocr_bakeoff_run.py``'s arguments inside the container.  A
    ``vram_limit_gib`` of None or 0 means no limit."""
    raise NotImplementedError


def new_batches(before: Set[str], after: Set[str]) -> List[str]:
    """The batch directories the run made, sorted."""
    raise NotImplementedError


def remote_run(argv: List[str], runs_dir: str,
               run: Optional[Callable[..., Any]] = None,
               python: Optional[str] = None) -> Dict[str, Any]:
    """In the container: run ``ocr_bakeoff_run.py argv`` and return
    ``returncode`` and ``batches`` (the new directories in
    ``runs_dir``).  ``run`` (default subprocess.run) and ``python``
    (default sys.executable) are replaceable for tests."""
    raise NotImplementedError


def build_app(modal: Any, image: Any, data: Any, cache: Any, gpu: str,
              timeout_minutes: int) -> Tuple[Any, Any]:
    """The Modal app and its GPU function (``remote_run``, then the
    Volumes committed), with ``data`` at ``DATA_MOUNT`` and ``cache`` at
    ``CACHE_MOUNT``."""
    raise NotImplementedError


def download_tree(volume: Any, prefix: str, local_dir: Path) -> List[Path]:
    """Copy every file under ``prefix`` on ``volume`` to the same
    relative path in ``local_dir``; return the local paths.  Raises
    ValueError for a path that would land outside ``local_dir``."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None, modal: Any = None) -> int:
    """Upload, run on Modal, download; 0 unless the runner failed.
    ``modal`` replaces the ``modal`` package, for tests."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
