"""pytest plugin: keep the operator's ``.skol_env`` out of tests.

``env_config._load_skol_env`` reads ``/home/skol/.skol_env`` and
``~/.skol_env`` once and caches the result in ``_skol_env_cache``.  On
a host where those files are readable (any member of group ``skol``)
every test that calls ``get_env_config()`` saw the operator's settings,
e.g. ``EXPERIMENT_NAME=production``, and CLI ``main()`` tests went on to
load the production experiment from whatever CouchDB answered
(2026-12-03: 141 failures on the spare laptop).

``env_config`` is imported under two names, ``env_config`` (``bin/`` on
``sys.path``) and ``bin.env_config``, and each copy has its own cache,
so both must be shielded.  For every test this plugin sets the cache of
every loaded copy to an empty dict, which ``_load_skol_env`` returns
without reading any file.  A test that wants file values sets the cache
itself, as ``ingestors/bhl_test.py`` does.

Loaded by the root ``conftest.py``.
"""
from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import List, Tuple

import pytest

ENV_CONFIG_MODULES: Tuple[str, ...] = ('env_config', 'bin.env_config')


def env_config_modules() -> List[ModuleType]:
    """Every loaded copy of ``env_config``: the names in
    ``ENV_CONFIG_MODULES`` that import, plus any other module in
    ``sys.modules`` with a ``_load_skol_env``, each once."""
    found: List[ModuleType] = []
    for name in ENV_CONFIG_MODULES:
        try:
            found.append(importlib.import_module(name))
        except ImportError:
            continue
    found.extend(module for module in list(sys.modules.values())
                 if module is not None
                 and hasattr(module, '_load_skol_env'))
    unique: List[ModuleType] = []
    for module in found:
        if not any(module is seen for seen in unique):
            unique.append(module)
    return unique


@pytest.fixture(autouse=True)
def _skol_env_shield(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each ``env_config`` copy an empty ``.skol_env`` cache."""
    for module in env_config_modules():
        monkeypatch.setattr(module, '_skol_env_cache', {}, raising=False)
