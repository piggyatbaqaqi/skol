"""Tests for skolweb/network_block.py (Trello hcjiUpEw).

The socket-blocking core shared by the Django test runner
(``skolweb.test_runner``) and the pytest network guard
(``pytest_network_guard.py``).  It must import without Django, so the
guard also protects tool environments that have none (docling3.14,
olmocr3.13).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import pytest_network_guard
from skolweb import network_block, test_runner

XFAIL = pytest.mark.xfail(
    strict=True, reason='hcjiUpEw: network_block not implemented yet')

DJANGO_DIR = Path(__file__).resolve().parent.parent


def _fresh_python(code: str) -> list[str]:
    """Run ``code`` in a new interpreter that has only django/ added to
    its path: no pytest, no network guard, no PYTHONPATH.  Returns its
    output lines."""
    prelude = f'import sys\nsys.path.insert(0, {str(DJANGO_DIR)!r})\n'
    done = subprocess.run(
        [sys.executable, '-I', '-c', prelude + code],
        capture_output=True, text=True, timeout=60, check=True)
    return done.stdout.splitlines()


def test_imports_without_django() -> None:
    lines = _fresh_python(
        'import skolweb.network_block\n'
        "print(sorted(m for m in sys.modules\n"
        "             if m == 'django' or m.startswith('django.')))\n")
    assert lines == ['[]']


@XFAIL
def test_install_blocks_and_uninstall_restores() -> None:
    # Port 9 on loopback refuses anyway, so only NetworkBlockedError (a
    # ConnectionRefusedError) shows the block.
    lines = _fresh_python('''
import socket
from skolweb import network_block as nb

def attempt():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect(('127.0.0.1', 9))
    except nb.NetworkBlockedError:
        print('blocked')
    except OSError:
        print('refused')
    finally:
        s.close()

nb.install()
attempt()
print(nb.attempts)
nb.uninstall()
print(nb.attempts)
attempt()
''')
    assert lines == ['blocked', "[\"('127.0.0.1', 9)\"]", '[]', 'refused']


@XFAIL
def test_blocked_error_is_a_refused_connection() -> None:
    # Code under test sees an ordinary refused connection.
    assert issubclass(network_block.NetworkBlockedError,
                      ConnectionRefusedError)


@XFAIL
def test_django_runner_shares_the_core() -> None:
    assert test_runner.NetworkBlockedError is network_block.NetworkBlockedError
    assert test_runner.attempts is network_block.attempts
    assert test_runner.install is network_block.install
    assert test_runner.uninstall is network_block.uninstall


@XFAIL
def test_pytest_guard_shares_the_error_and_attempts() -> None:
    assert (pytest_network_guard.NetworkBlockedError
            is network_block.NetworkBlockedError)
    assert pytest_network_guard.attempts is network_block.attempts
