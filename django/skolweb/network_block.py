"""Socket blocking for tests, without Django (Trello hcjiUpEw).

Skeleton: the implementation moves here from ``skolweb.test_runner``.
"""
from typing import List

attempts: List[str] = []


class NetworkBlockedError(Exception):
    """Skeleton."""


def install() -> None:
    """Skeleton."""
    raise NotImplementedError


def uninstall() -> None:
    """Skeleton."""
    raise NotImplementedError
