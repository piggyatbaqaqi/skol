"""Tests for ingestors/ingestor.py: the base class's delegation to its
HTTP client."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import List
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.ingestor import Ingestor  # noqa: E402
from ingestors.rate_limited_client import RateLimitedHttpClient  # noqa: E402

INGESTOR_SOURCE = Path(__file__).resolve().parent / 'ingestor.py'


def _http_client_attributes() -> List[str]:
    """Every ``self.http_client.<name>`` that ingestor.py uses."""
    tree = ast.parse(INGESTOR_SOURCE.read_text())
    names = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == 'http_client'
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == 'self'):
            names.add(node.attr)
    return sorted(names)


def test_finds_the_delegations() -> None:
    # Guards the parametrized test below against vacuously passing.
    assert {'get', 'retry_with_backoff'} <= set(_http_client_attributes())


@pytest.mark.parametrize('name', _http_client_attributes())
def test_every_delegation_names_a_real_client_attribute(name: str) -> None:
    # f6b9b48 (2026-06-24) removed three client methods and left the
    # base class delegating to nothing; this catches the next one.
    client = RateLimitedHttpClient(user_agent='test-agent')
    assert hasattr(client, name)


class _Minimal(Ingestor):
    def ingest(self) -> None:
        pass


def _minimal() -> _Minimal:
    robot_parser = MagicMock()
    robot_parser.can_fetch.return_value = True
    return _Minimal(db=MagicMock(), user_agent='test-agent',
                    robot_parser=robot_parser, verbosity=0)


def test_a_new_ingestor_has_no_failures() -> None:
    # bin/ingest --static counts a source done only when its run ends
    # with no failures, so every ingestor must have the list.
    assert _minimal().failures == []


def test_record_failure_keeps_order() -> None:
    ing = _minimal()
    ing.record_failure('first')
    ing.record_failure('second')
    assert ing.failures == ['first', 'second']


def test_failures_are_per_instance() -> None:
    a, b = _minimal(), _minimal()
    a.record_failure('only a')
    assert b.failures == []


# Trello hHH7ODMS (https://trello.com/c/hHH7ODMS): bin/ingest.py refuses
# --dry-run for an ingestor that does not declare it honours dry_run,
# rather than let **kwargs swallow it and write for real.
@pytest.mark.xfail(strict=True, reason='SUPPORTS_DRY_RUN not added yet '
                   '(Trello hHH7ODMS)')
def test_ingestors_do_not_support_dry_run_by_default() -> None:
    assert getattr(Ingestor, 'SUPPORTS_DRY_RUN') is False
