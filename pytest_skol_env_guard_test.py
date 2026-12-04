"""Tests for pytest_skol_env_guard.py."""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

import pytest_skol_env_guard as guard

# As the bin/ tests do: they import ``env_config`` with bin/ on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'bin'))

NOT_YET = pytest.mark.xfail(strict=True, reason='shield not implemented')


@NOT_YET
def test_env_config_modules_finds_both_copies() -> None:
    names = {m.__name__ for m in guard.env_config_modules()}
    assert {'env_config', 'bin.env_config'} <= names


def test_both_copies_are_distinct_modules() -> None:
    # The reason both names are shielded: two caches, not one.
    assert (importlib.import_module('env_config')
            is not importlib.import_module('bin.env_config'))


@NOT_YET
def test_env_config_modules_finds_another_alias(
        monkeypatch: pytest.MonkeyPatch) -> None:
    alias = types.ModuleType('skol.bin.env_config')
    setattr(alias, '_load_skol_env', lambda: {})
    monkeypatch.setitem(sys.modules, alias.__name__, alias)
    assert alias in guard.env_config_modules()


def test_env_config_modules_lists_each_module_once() -> None:
    modules = guard.env_config_modules()
    assert len(modules) == len({id(m) for m in modules})


def test_env_config_modules_skips_unimportable_names(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, 'ENV_CONFIG_MODULES',
                        ('no_such_module_for_skol_env_guard',))
    guard.env_config_modules()   # no ImportError


@NOT_YET
@pytest.mark.parametrize('name', guard.ENV_CONFIG_MODULES)
def test_this_session_cache_is_empty(name: str) -> None:
    assert importlib.import_module(name)._skol_env_cache == {}


@NOT_YET
@pytest.mark.parametrize('name', guard.ENV_CONFIG_MODULES)
def test_a_readable_skol_env_does_not_leak(
        name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / '.skol_env').write_text('EXPERIMENT_NAME=leaked\n')
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('EXPERIMENT_NAME', raising=False)
    module = importlib.import_module(name)
    assert module._load_skol_env() == {}
    assert module._get_env('EXPERIMENT_NAME', 'default') == 'default'


def test_a_test_may_set_its_own_cache(
        monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module('env_config')
    monkeypatch.setattr(module, '_skol_env_cache', {'BHL_API_KEY': 'k'})
    assert module._load_skol_env() == {'BHL_API_KEY': 'k'}
