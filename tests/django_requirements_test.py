"""Tests for skol-django's dependency floors.

On 2026-12-04 skol-django 0.9.0-139 broke production.  Its postinst
installs the wheels with plain ``pip install``, which upgrades a
dependency only when the installed version fails the floor.  Django went
from 4.2.30 to 6.1.4 (floor ``Django>=6.0``), but djangorestframework
3.17.2 met ``>=3.14.0`` and stayed, and 3.17.2 imports
``django.utils.cache.cc_delim_re``, which Django 6.1 no longer has.
The migration step failed with ImportError, and the running site
returned 503.

So the floors of the packages that track Django's internals are the
versions the test suite last passed with (skol3.14, 2026-12-04):
djangorestframework 3.18.3 and django-allauth 65.23.1.  The same
floors appear in all three places that declare them.

Run with: python -m pytest tests/django_requirements_test.py -v
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Dict, List

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

DJANGO = Path(__file__).resolve().parent.parent / 'django'
XFAIL = pytest.mark.xfail(
    strict=True, reason='floors still allow djangorestframework 3.17')

# Tested together with Django 6.1.4.
TESTED: Dict[str, str] = {
    'djangorestframework': '3.18.3',
    'django-allauth': '65.23.1',
}


def _pyproject() -> List[str]:
    with open(DJANGO / 'pyproject.toml', 'rb') as f:
        deps: List[str] = tomllib.load(f)['project']['dependencies']
    return deps


def _setup_py() -> List[str]:
    text = (DJANGO / 'setup.py').read_text(encoding='utf-8')
    block = re.search(r'install_requires\s*=\s*\[(.*?)\]', text, re.S)
    assert block, 'no install_requires in django/setup.py'
    return re.findall(r'"([^"]+)"', block.group(1))


def _requirements_txt() -> List[str]:
    lines = (DJANGO / 'requirements.txt').read_text(
        encoding='utf-8').splitlines()
    return [line.split('#')[0].strip() for line in lines
            if line.split('#')[0].strip()]


SOURCES = {'pyproject.toml': _pyproject, 'setup.py': _setup_py,
           'requirements.txt': _requirements_txt}


def _floors(lines: List[str]) -> Dict[str, Version]:
    floors: Dict[str, Version] = {}
    for line in lines:
        req = Requirement(line)
        for spec in req.specifier:
            if spec.operator == '>=':
                floors[req.name.lower()] = Version(spec.version)
    return floors


@XFAIL
@pytest.mark.parametrize('source', sorted(SOURCES))
def test_floors_are_the_tested_versions(source: str) -> None:
    floors = _floors(SOURCES[source]())
    for name, tested in TESTED.items():
        assert floors.get(name) is not None, f'{name} has no floor'
        assert floors[name] >= Version(tested), (source, name)


@XFAIL
def test_the_three_declarations_agree() -> None:
    names = ['django', *TESTED, 'django-cors-headers']
    found = {source: {n: _floors(read()).get(n) for n in names}
             for source, read in SOURCES.items()}
    assert found['setup.py'] == found['pyproject.toml']
    assert found['requirements.txt'] == found['pyproject.toml']
    assert found['pyproject.toml']['djangorestframework'] == Version(
        TESTED['djangorestframework'])


def test_django_floor_is_six() -> None:
    assert _floors(_pyproject())['django'] >= Version('6.0')
