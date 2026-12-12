"""Tests for pytest_network_guard.py (Trello KosomUsu)."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import pytest_network_guard as guard

REPO = Path(__file__).resolve().parent
DJANGO_DIR = REPO / 'django'


def _connect(address: tuple, family: int = socket.AF_INET) -> None:
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.settimeout(2)   # an unguarded connect to TEST-NET would hang
    try:
        sock.connect(address)
    finally:
        sock.close()


def _ipv6_loopback() -> bool:
    try:
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.bind(('::1', 0))
        s.close()
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------
# This session: the root conftest loads the guard
# ---------------------------------------------------------------------

def test_this_session_blocks_inet_connect() -> None:
    # Port 9 refuses anyway, so only NetworkBlockedError (a subclass of
    # ConnectionRefusedError) shows the guard.
    try:
        with pytest.raises(guard.NetworkBlockedError):
            _connect(('127.0.0.1', 9))
    finally:
        guard.attempts.clear()   # this test's own attempt must not fail it


def test_this_session_blocks_localhost_by_name() -> None:
    try:
        with pytest.raises(guard.NetworkBlockedError):
            _connect(('localhost', 9))
    finally:
        guard.attempts.clear()


def test_this_session_blocks_other_hosts_even_on_ephemeral_ports() -> None:
    # 192.0.2.1 is TEST-NET-1: nothing answers, so only the guard can
    # raise NetworkBlockedError (unguarded, the connect times out).
    try:
        with pytest.raises(guard.NetworkBlockedError):
            _connect(('192.0.2.1', 40000))
    finally:
        guard.attempts.clear()


def test_this_session_allows_loopback_ephemeral_ports() -> None:
    # Spark's py4j gateway, and any port-0 test server, live here
    # (operator's choice, 2026-11-24).  Service ports (CouchDB 5984,
    # Redis 6380) are below the kernel's ephemeral range.
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(('127.0.0.1', 0))
    server.listen(1)
    try:
        _connect(server.getsockname())
    finally:
        server.close()
    assert guard.attempts == []


@pytest.mark.skipif(not _ipv6_loopback(), reason='no IPv6 loopback')
def test_this_session_allows_ipv6_loopback_ephemeral_ports() -> None:
    server = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    server.bind(('::1', 0))
    server.listen(1)
    try:
        _connect(server.getsockname()[:2], socket.AF_INET6)
    finally:
        server.close()
    assert guard.attempts == []


def test_this_session_leaves_unix_sockets_alone() -> None:
    a, b = socket.socketpair(socket.AF_UNIX)
    try:
        a.sendall(b'ok')
        assert b.recv(2) == b'ok'
    finally:
        a.close()
        b.close()


def test_this_session_turns_off_the_couchdb_sync() -> None:
    # Read by django/skolweb/settings.py when Django settings load,
    # which root-suite tests do at import time (bin/daily_report_test.py).
    # Settings configured before the guard starts (pytest-django, in the
    # Django suite) are covered by test_django_suite_under_pytest_is_guarded.
    assert os.environ.get('COUCHDB_SYNC_ENABLED') == 'false'


# ---------------------------------------------------------------------
# The plugin's behaviour, in a separate pytest process
# ---------------------------------------------------------------------

LISTENER = '''
import socket

import pytest


@pytest.fixture
def server():
    """A loopback listener on a port below the ephemeral range, where
    services live, so the guard blocks it."""
    for port in range(20000, 32000):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(('127.0.0.1', port))
        except OSError:
            s.close()
            continue
        s.listen(1)
        yield s.getsockname()
        s.close()
        return
    pytest.skip('no free port in 20000-31999')
'''


@pytest.fixture
def isolated(pytester: pytest.Pytester,
             monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A pytester whose subprocess can import the plugin (and not the
    repo's conftest, so the plugin is loaded only by ``-p``)."""
    monkeypatch.setenv('PYTHONPATH', str(REPO))
    pytester.makeconftest(LISTENER)
    return pytester


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest_subprocess(
        '-p', 'pytest_network_guard', '-p', 'no:cacheprovider', *args)


def test_a_test_that_connected_fails_naming_the_address(
        isolated: pytest.Pytester) -> None:
    # The code under test swallows the error, as the Django views did.
    isolated.makepyfile('''
        import socket

        def test_swallows(server):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect(server)
            except OSError:
                pass
            finally:
                s.close()
    ''')
    result = _run(isolated)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(['*outbound network*127.0.0.1*'])


def test_a_test_that_stays_off_the_network_passes(
        isolated: pytest.Pytester) -> None:
    isolated.makepyfile('''
        def test_quiet():
            assert 1 + 1 == 2
    ''')
    _run(isolated).assert_outcomes(passed=1)


def test_allow_network_exempts_one_test(isolated: pytest.Pytester) -> None:
    isolated.makepyfile('''
        import socket

        import pytest

        @pytest.mark.allow_network
        def test_talks_to_loopback(server):
            s = socket.create_connection(server)
            s.close()

        def test_still_blocked(server):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect(server)
            except OSError:
                pass
            finally:
                s.close()
    ''')
    result = _run(isolated, '--strict-markers')
    result.assert_outcomes(passed=1, failed=1)


def test_the_guard_loads_and_blocks_without_django(
        isolated: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    # Tool environments such as docling3.14 have no Django, and the
    # plugin used to fail to load there (Trello hcjiUpEw).  A django
    # package that refuses to import stands in for the missing one: the
    # subprocess's working directory comes first on its path.  Such an
    # environment has no pytest-django either, and other root-suite
    # modules set DJANGO_SETTINGS_MODULE, which pytest-django acts on.
    monkeypatch.delenv('DJANGO_SETTINGS_MODULE', raising=False)
    isolated.mkpydir('django').joinpath('__init__.py').write_text(
        "raise ImportError('no Django in this environment')\n")
    isolated.makepyfile('''
        import socket

        import pytest

        def test_django_is_absent():
            with pytest.raises(ImportError):
                import django.test  # noqa: F401

        def test_blocked(server):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect(server)
            except OSError:
                pass
            finally:
                s.close()
    ''')
    result = _run(isolated, '-p', 'no:django')
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(['*outbound network*127.0.0.1*'])


# ---------------------------------------------------------------------
# The Django suite under pytest gets the guard too (django/conftest.py)
# ---------------------------------------------------------------------

def test_django_suite_under_pytest_is_guarded() -> None:
    # The two tests that check NetworkGuardRunner's session state; under
    # pytest they failed (2026-11-24).  Neither writes to CouchDB.
    tests = [
        'search/tests/test_network_guard.py::TestNetworkGuard'
        '::test_inet_connect_is_blocked',
        'search/tests/test_couchdb_sync_gate.py::TestCouchdbSyncGate'
        '::test_test_runner_disables_the_sync',
    ]
    proc = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
         *tests],
        cwd=DJANGO_DIR, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:]
