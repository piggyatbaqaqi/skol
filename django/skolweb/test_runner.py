"""Django test runner that blocks outbound network connections.

Tests must not reach real services.  Without this guard, 25 search tests
sent requests to the developer's local CouchDB, some with mock
credentials, and two full runs within a few minutes locked the CouchDB
admin account (2026-11-17).  The views swallowed the failures, so every
test still passed and nothing showed the leak.

While the runner is active, connecting an INET or INET6 socket raises
``NetworkBlockedError`` (a ``ConnectionRefusedError``, so code under
test sees an ordinary refused connection), and the test that tried it
fails, naming the addresses.  Unix sockets are unaffected.  The
Collection -> CouchDB sync (``COUCHDB_SYNC_ENABLED``) is turned off, so
saving a Collection in a test writes nothing to CouchDB.

Configured as ``TEST_RUNNER`` in skolweb/settings.py.  The socket
blocking itself is in skolweb/network_block.py, which needs no Django.
"""
import sys
import unittest
from typing import Any, Optional, Type

from django.test.runner import DiscoverRunner

# The Django-free core lives in skolweb.network_block, so the pytest
# guard can load without Django; re-exported here for the runner's users.
from skolweb.network_block import (  # noqa: F401
    NetworkBlockedError,
    attempts,
    install,
    uninstall,
)

__all__ = ['NetworkBlockedError', 'NetworkGuardResult', 'NetworkGuardRunner',
           'attempts', 'install', 'uninstall']


class NetworkGuardResult(unittest.TextTestResult):
    """Fails a test that attempted an outbound connection."""

    def startTest(self, test: unittest.TestCase) -> None:
        attempts.clear()
        super().startTest(test)

    def stopTest(self, test: unittest.TestCase) -> None:
        if attempts:
            targets = ', '.join(sorted(set(attempts)))
            attempts.clear()
            try:
                raise AssertionError(
                    f'test made outbound network connection(s): {targets}.  '
                    f'Patch the call (requests, get_experiment_config, ...) '
                    f'instead.')
            except AssertionError:
                self.addFailure(test, sys.exc_info())
        super().stopTest(test)


class NetworkGuardRunner(DiscoverRunner):
    """DiscoverRunner with outbound network blocked for every test."""

    def get_resultclass(self) -> Optional[Type[unittest.TextTestResult]]:
        base = super().get_resultclass()
        if base is None:
            return NetworkGuardResult
        return type(f'NetworkGuard{base.__name__}',
                    (NetworkGuardResult, base), {})

    def setup_test_environment(self, **kwargs: Any) -> None:
        super().setup_test_environment(**kwargs)
        from django.conf import settings
        self._sync_was = getattr(settings, 'COUCHDB_SYNC_ENABLED', True)
        settings.COUCHDB_SYNC_ENABLED = False
        install()

    def teardown_test_environment(self, **kwargs: Any) -> None:
        uninstall()
        from django.conf import settings
        settings.COUCHDB_SYNC_ENABLED = self._sync_was
        super().teardown_test_environment(**kwargs)
