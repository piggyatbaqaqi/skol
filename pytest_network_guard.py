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
  ``ConnectionRefusedError``); Unix sockets are unaffected;
* a test that attempted such a connection fails, naming the address,
  even if the code under test swallowed the error;
* ``COUCHDB_SYNC_ENABLED`` is off, both in the environment (read when
  Django settings load) and on ``django.conf.settings`` once configured;
* ``@pytest.mark.allow_network`` exempts one test.

The blocking itself is ``skolweb.test_runner``'s, shared with the Django
runner.

SKELETON: no hooks yet; behaviour lands after the tests are approved.
"""
from __future__ import annotations

import sys
from pathlib import Path

_DJANGO_DIR = str(Path(__file__).resolve().parent / 'django')
if _DJANGO_DIR not in sys.path:
    sys.path.insert(0, _DJANGO_DIR)

from skolweb.test_runner import (  # noqa: E402
    NetworkBlockedError,
    attempts,
)

__all__ = ['NetworkBlockedError', 'attempts']
