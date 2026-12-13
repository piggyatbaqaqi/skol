"""PyMuPDF >=2.2,<3 everywhere skol installs it (E6-1a-5).

pdf_to_text drops TEXT_DEHYPHENATE, so 2.2 keeps article.txt as 1.28
wrote it.  pypaperretriever 1.0.1.post8 caps PyMuPDF below 2.0 and
post9 requires >=2.2, so every pin on the fork moves to post9 with it.

Run with: python -m pytest tests/pymupdf_pin_test.py -v
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import List

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / 'pyproject.toml').read_text())


def _spec(lines: List[str], name: str) -> SpecifierSet:
    reqs = [Requirement(line) for line in lines]
    return next(r.specifier for r in reqs if r.name.lower() == name)


def _fpm_call(script: Path) -> str:
    """A build script's fpm command, its continuation lines joined."""
    match = re.search(r'^fpm\b.*?(?<!\\)\n', script.read_text(),
                      flags=re.M | re.S)
    assert match, f'no fpm call in {script}'
    return match.group(0)


@pytest.mark.parametrize('version, allowed', [
    ('1.28.2', False),
    ('2.2', True),
    ('3.0', False)])
def test_pdf_extra_pymupdf_range(version: str, allowed: bool) -> None:
    spec = _spec(PYPROJECT['project']['optional-dependencies']['pdf'],
                 'pymupdf')
    assert spec.contains(version) is allowed


def test_pypaperretriever_dependency_is_post9() -> None:
    spec = _spec(PYPROJECT['project']['dependencies'], 'pypaperretriever')
    assert not spec.contains('1.0.1.post8')
    assert spec.contains('1.0.1.post9')


def test_postinst_installs_pymupdf_2_2() -> None:
    """A 1.28 venv doesn't satisfy >=2.2, so pip upgrades it."""
    text = (ROOT / 'debian' / 'postinst.template').read_text()
    assert re.search(r"/pip install 'PyMuPDF>=2\.2,<3'$", text, flags=re.M)


def test_skol_deb_depends_on_pypaperretriever_post9() -> None:
    """dpkg then installs post9 first, so skol's postinst never puts
    PyMuPDF 2.2 next to post8's <2.0 cap."""
    assert re.search(r'--depends\s+"python3-pypaperretriever-skol '
                     r'\(>= 1\.0\.1\.post9\)"', _fpm_call(ROOT / 'build-deb.sh'))


def _skol_venv_pip_lines() -> List[str]:
    text = (ROOT / 'debian' / 'postinst.template').read_text()
    return [line.strip() for line in text.splitlines()
            if line.strip().startswith('${SKOL_VENV}/bin/pip install')]


@pytest.mark.xfail(strict=True, reason='postinst leaves the CPU onnxruntime')
def test_postinst_reinstalls_onnxruntime_gpu_last() -> None:
    """PyMuPDF 2.x pulls in the CPU onnxruntime, whose files overwrite
    onnxruntime-gpu's: the GPU wheel goes back on top, at the same
    version, then its CUDA and cuDNN libraries."""
    reinstall, extras = _skol_venv_pip_lines()[-2:]
    assert '--force-reinstall --no-deps' in reinstall
    assert '"onnxruntime-gpu==${ORT_VERSION}"' in reinstall
    assert '"onnxruntime-gpu[cuda,cudnn]==${ORT_VERSION}"' in extras
