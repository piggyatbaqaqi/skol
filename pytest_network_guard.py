"""pytest plugin: block outbound network and the CouchDB sync in tests.

The Django suite's ``NetworkGuardRunner`` (django/skolweb/test_runner.py)
does this for ``manage.py test`` only.  Under pytest nothing did: the
root suite's ``bin/daily_report_test.py`` and any pytest run of the
Django suite wrote test collections into the developer's local CouchDB
through the Collection post_save signal (2026-11-24, ~300 documents;
Trello KosomUsu).

Loaded by the root ``conftest.py`` and by ``django/conftest.py``.  For
the length of a pytest session:

* connecting an INET or INET6 socket raises ``NetworkBlockedError`` (a
  ``ConnectionRefusedError``), except to a loopback address on a port in
  the kernel's ephemeral range (Spark's py4j gateway lives there;
  services such as CouchDB 5984 and Redis 6380 listen below it); Unix
  sockets are unaffected;
* a test that attempted such a connection fails, naming the address,
  even if the code under test swallowed the error;
* ``COUCHDB_SYNC_ENABLED`` is off, both in the environment (read when
  Django settings load) and on ``django.conf.settings`` once configured;
* ``@pytest.mark.allow_network`` exempts one test.

``NetworkBlockedError`` and ``attempts`` come from
``skolweb.network_block``, which needs no Django, so the guard also
loads in tool environments without it.  They are shared with the Django
runner (``skolweb.test_runner``), whose blocking has no exemption.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Generator, Optional, Tuple

import pytest

_DJANGO_DIR = str(Path(__file__).resolve().parent / 'django')
if _DJANGO_DIR not in sys.path:
    sys.path.insert(0, _DJANGO_DIR)

from skolweb.network_block import (  # noqa: E402
    NetworkBlockedError,
    attempts,
)

__all__ = ['NetworkBlockedError', 'attempts']

_SYNC_ENV = 'COUCHDB_SYNC_ENABLED'
_MARKER = 'allow_network'
_env_was: Optional[str] = None
_PORT_RANGE_FILE = '/proc/sys/net/ipv4/ip_local_port_range'
_DEFAULT_EPHEMERAL = (32768, 60999)
_BLOCKED_FAMILIES = (socket.AF_INET, socket.AF_INET6)
_saved: Optional[Tuple[Callable[..., Any], Callable[..., Any]]] = None


def ephemeral_range() -> Tuple[int, int]:
    """The kernel's ephemeral port range (Linux), else the Linux
    default."""
    try:
        with open(_PORT_RANGE_FILE) as f:
            low, high = (int(x) for x in f.read().split())
        return low, high
    except (OSError, ValueError):
        return _DEFAULT_EPHEMERAL


def _is_loopback(host: Any) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(str(host).split('%')[0]).is_loopback
    except ValueError:
        return False


def is_exempt(address: Any) -> bool:
    """A loopback address on a port in the ephemeral range."""
    if not isinstance(address, tuple) or len(address) < 2:
        return False
    host, port = address[0], address[1]
    if not isinstance(port, int) or not _is_loopback(host):
        return False
    low, high = ephemeral_range()
    return low <= port <= high


def _blocking(original: Callable[..., Any]) -> Callable[..., Any]:
    def guarded(self: socket.socket, address: Any) -> Any:
        if self.family in _BLOCKED_FAMILIES and not is_exempt(address):
            attempts.append(repr(address))
            raise NetworkBlockedError(
                f'outbound network blocked during tests: {address!r}')
        return original(self, address)
    return guarded


def install() -> None:
    """Block INET connections, bar the exemption (idempotent)."""
    global _saved
    if _saved is not None:
        return
    _saved = (socket.socket.connect, socket.socket.connect_ex)
    socket.socket.connect = _blocking(_saved[0])  # type: ignore[method-assign]
    socket.socket.connect_ex = _blocking(_saved[1])  # type: ignore[method-assign]


def uninstall() -> None:
    """Restore normal connections."""
    global _saved
    if _saved is None:
        return
    socket.socket.connect, socket.socket.connect_ex = _saved  # type: ignore[method-assign]
    _saved = None
    attempts.clear()


def _sync_off_on_configured_settings() -> None:
    """Turn the sync off on Django settings loaded before the guard
    (pytest-django in the Django suite).  Settings loaded later read
    the environment."""
    if 'django' not in sys.modules:
        return
    from django.conf import settings
    if settings.configured:
        settings.COUCHDB_SYNC_ENABLED = False


def pytest_configure(config: pytest.Config) -> None:
    global _env_was
    config.addinivalue_line(
        'markers',
        f'{_MARKER}: let this test make outbound network connections '
        f'(pytest_network_guard)')
    _env_was = os.environ.get(_SYNC_ENV)
    os.environ[_SYNC_ENV] = 'false'
    _sync_off_on_configured_settings()
    install()


def pytest_sessionstart(session: pytest.Session) -> None:
    _sync_off_on_configured_settings()


def pytest_unconfigure(config: pytest.Config) -> None:
    uninstall()
    if _env_was is None:
        os.environ.pop(_SYNC_ENV, None)
    else:
        os.environ[_SYNC_ENV] = _env_was


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, Any]:
    """Fail a test that attempted an outbound connection, even if the
    code under test swallowed the error."""
    if item.get_closest_marker(_MARKER) is not None:
        uninstall()
        try:
            return (yield)
        finally:
            install()
    attempts.clear()
    result = yield
    if attempts:
        targets = ', '.join(sorted(set(attempts)))
        attempts.clear()
        pytest.fail(
            f'test made outbound network connection(s): {targets}.  '
            f'Patch the call (requests, get_experiment_config, ...) '
            f'instead, or mark the test @pytest.mark.{_MARKER}.',
            pytrace=False)
    return result
