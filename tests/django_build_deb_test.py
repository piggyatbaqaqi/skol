"""Tests for django/build-deb.sh's packaging of pypaperretriever.

On 2026-12-04 skol-django 0.9.0-138 failed to install on production:

    trying to overwrite '/opt/skol/wheels/pypaperretriever-1.0.1.post7-
    py3-none-any.whl', which is also in package
    python3-pypaperretriever-skol 1.0.1.post7

The pypaperretriever fork has its own deb, python3-pypaperretriever-skol
(``../pypaperretriever/build_deb.sh``), which ships that wheel to
/opt/skol/wheels, where skol-django's postinst installs every wheel
from.  skol-django 0.9.0-131 carried post6, so the paths never met; once
both carried post7, dpkg refused.  One package must own the file:
skol-django stops staging the wheel and depends on the package.

The same script still required a react-pdf checkout beside skol.
Nothing has used it since f374a1a (2026-01-26), and since Trello #505
the frontend uses no PDF library at all.

Run with: python -m pytest tests/django_build_deb_test.py -v
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / 'django' / 'build-deb.sh'
XFAIL = pytest.mark.xfail(
    strict=True,
    reason='build-deb.sh still stages the pypaperretriever wheel')


def _code_lines() -> List[str]:
    """The script's lines, without comments and blank lines."""
    lines = []
    for line in SCRIPT.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            lines.append(stripped)
    return lines


def _fpm_call() -> str:
    """The fpm command, its continuation lines joined."""
    text = SCRIPT.read_text(encoding='utf-8')
    match = re.search(r'^fpm\b.*?(?<!\\)\n', text, flags=re.M | re.S)
    assert match, 'no fpm call in build-deb.sh'
    return match.group(0)


@XFAIL
def test_the_pypaperretriever_wheel_is_not_staged() -> None:
    staged = [line for line in _code_lines()
              if 'pypaperretriever' in line and line.startswith('cp ')]
    assert staged == []


@XFAIL
def test_the_build_does_not_need_a_pypaperretriever_checkout() -> None:
    assert not any('PYPAPERRETRIEVER_DIST' in line
                   for line in _code_lines())


@XFAIL
def test_skol_django_depends_on_the_pypaperretriever_package() -> None:
    """At least the version skol-django last carried, post7."""
    assert re.search(
        r'--depends\s+"python3-pypaperretriever-skol '
        r'\(>= 1\.0\.1\.post7\)"', _fpm_call())


@pytest.mark.xfail(strict=True,
                   reason='build-deb.sh still requires a react-pdf checkout')
def test_the_build_does_not_need_a_react_pdf_checkout() -> None:
    assert not any('REACT_PDF' in line for line in _code_lines())


def test_skol_django_still_depends_on_skol() -> None:
    assert re.search(r'--depends\s+skol\b', _fpm_call())
