"""Socket blocking for tests, without Django (Trello hcjiUpEw).

The core shared by the Django test runner (``skolweb.test_runner``) and
the pytest network guard (``pytest_network_guard.py``).  It uses only the
standard library, so the guard also loads in tool environments that have
no Django (docling3.14, olmocr3.13).

While installed, connecting an INET or INET6 socket raises
``NetworkBlockedError`` (a ``ConnectionRefusedError``, so code under
test sees an ordinary refused connection) and records the address in
``attempts``.  Unix sockets are unaffected.
"""
import socket
from typing import Any, Callable, List, Optional, Tuple

# Addresses connected to since the current test started.
attempts: List[str] = []

_BLOCKED_FAMILIES = (socket.AF_INET, socket.AF_INET6)
_saved: Optional[Tuple[Callable[..., Any], Callable[..., Any]]] = None


class NetworkBlockedError(ConnectionRefusedError):
    """Raised for an outbound connection attempted during a test."""


def _blocking(original: Callable[..., Any]) -> Callable[..., Any]:
    def guarded(self: socket.socket, address: Any) -> Any:
        if self.family in _BLOCKED_FAMILIES:
            attempts.append(repr(address))
            raise NetworkBlockedError(
                f'outbound network blocked during tests: {address!r}')
        return original(self, address)
    return guarded


def install() -> None:
    """Block INET connections (idempotent)."""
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
