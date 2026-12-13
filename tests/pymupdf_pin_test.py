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
PENDING = pytest.mark.xfail(strict=True, reason='PyMuPDF 2.2 not pinned yet')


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
    pytest.param('1.28.2', False, marks=PENDING),
    ('2.2', True),
    pytest.param('3.0', False, marks=PENDING)])
def test_pdf_extra_pymupdf_range(version: str, allowed: bool) -> None:
    spec = _spec(PYPROJECT['project']['optional-dependencies']['pdf'],
                 'pymupdf')
    assert spec.contains(version) is allowed


@PENDING
def test_pypaperretriever_dependency_is_post9() -> None:
    spec = _spec(PYPROJECT['project']['dependencies'], 'pypaperretriever')
    assert not spec.contains('1.0.1.post8')
    assert spec.contains('1.0.1.post9')


@PENDING
def test_postinst_installs_pymupdf_2_2() -> None:
    """A 1.28 venv doesn't satisfy >=2.2, so pip upgrades it."""
    text = (ROOT / 'debian' / 'postinst.template').read_text()
    assert re.search(r"/pip install 'PyMuPDF>=2\.2,<3'$", text, flags=re.M)


@PENDING
def test_skol_deb_depends_on_pypaperretriever_post9() -> None:
    """dpkg then installs post9 first, so skol's postinst never puts
    PyMuPDF 2.2 next to post8's <2.0 cap."""
    assert re.search(r'--depends\s+"python3-pypaperretriever-skol '
                     r'\(>= 1\.0\.1\.post9\)"', _fpm_call(ROOT / 'build-deb.sh'))
