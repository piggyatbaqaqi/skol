"""Tests for ingestors/user_agent.py: SKOL identifies itself, with a
contact address, to every external service."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ingestors import gnfinder_client, gnparser_client  # noqa: E402
from ingestors.user_agent import (  # noqa: E402
    CONTACT_ENV, DEFAULT_CONTACT, skol_user_agent)

EXPECTED = ('SKOL/1.0 (synoptickeyof.life scraper; '
            '+https://synoptickeyof.life; mailto:piggy@synoptickeyof.life)')


@pytest.fixture(autouse=True)
def _no_contact_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONTACT_ENV, raising=False)


# --- the string ------------------------------------------------------------

def test_default_user_agent() -> None:
    assert DEFAULT_CONTACT == 'piggy@synoptickeyof.life'
    assert skol_user_agent() == EXPECTED


def test_contact_argument_beats_environment_beats_default(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CONTACT_ENV, 'scraper@synoptickeyof.life')
    assert skol_user_agent().endswith('mailto:scraper@synoptickeyof.life)')
    assert skol_user_agent('ops@example.org').endswith(
        'mailto:ops@example.org)')


@pytest.mark.parametrize('bad', [
    '', 'nobody', 'a b@example.org', 'a@example.org\r\nX-Evil: 1',
    'a@example.org)', '<a@example.org>'])
def test_refuses_a_contact_that_is_not_a_plain_address(bad: str) -> None:
    with pytest.raises(ValueError):
        skol_user_agent(bad)


def test_is_a_safe_header_value() -> None:
    value = skol_user_agent()
    assert value.isascii() and value.isprintable()


# --- the shared rate-limited client ----------------------------------------

def test_rate_limited_client_defaults_to_skol_user_agent(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from ingestors import rate_limited_client
    from pypaperretriever.http_client import HttpClient

    sent: List[Dict[str, Any]] = []

    def fake_send(method: str, url: str, **kwargs: Any) -> Any:
        sent.append(kwargs)

        class Response:
            status_code = 200
            headers: Dict[str, str] = {}
        return Response()

    monkeypatch.setattr(HttpClient, '_send', staticmethod(fake_send))
    client = rate_limited_client.RateLimitedHttpClient(
        rate_limit_min_ms=0, rate_limit_max_ms=0)
    assert client.user_agent == EXPECTED
    client.get('https://example.org/x')
    assert sent[0]['headers']['User-Agent'] == EXPECTED


# --- clients that call requests directly -----------------------------------

class _Reply:
    """A reply carrying ``payload`` as its JSON: gnparser answers with a
    list, gnfinder with ``{"names": [...]}``."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Any:
        return self.payload


def test_gnparser_identifies_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Dict[str, Any] = {}

    def fake_get(url: str, **kwargs: Any) -> _Reply:
        seen.update(kwargs)
        return _Reply([])

    monkeypatch.setattr(gnparser_client.requests, 'get', fake_get)
    gnparser_client.parse_authorship_after_name('Fr. 1821')
    assert seen['headers']['User-Agent'] == EXPECTED


def test_gnfinder_identifies_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Reply:
        seen.update(kwargs)
        return _Reply({'names': []})

    monkeypatch.setattr(gnfinder_client.requests, 'post', fake_post)
    gnfinder_client.find_names('Amanita muscaria grows here.')
    assert seen['headers']['User-Agent'] == EXPECTED


# --- no other User-Agent anywhere ------------------------------------------

# A User-Agent written as a string literal: an assignment or keyword
# argument (user_agent = '...', _USER_AGENT = ('...'), user_agent: str =
# '...') or a header entry ('User-Agent': '...').
_LITERAL = re.compile(
    r"""(?ix)
    \w* user[_-]?agents? \w* \s* (?: : \s* [\w\[\], ]+ )? = \s*
        (?: \( \s* $ | \(? \s* [rbfu]* ['"] )
    | ['"] user-agent ['"] \s* : \s* [rbfu]* ['"]""")

_SCANNED = ('ingestors', 'bin', 'fixes')


def _literal_user_agents() -> List[str]:
    found = []
    for top in _SCANNED:
        for path in sorted((REPO / top).rglob('*.py')):
            if path.name.endswith('_test.py') or path.name == 'user_agent.py':
                continue
            for number, line in enumerate(
                    path.read_text(encoding='utf-8').splitlines(), 1):
                if _LITERAL.search(line):
                    found.append(f'{path.relative_to(REPO)}:{number}')
    return found


def test_the_scan_finds_literals() -> None:
    # Guards the scan itself, so the next test cannot pass vacuously.
    for line in ("_USER_AGENT = 'skol/1.0'",
                 '_NCBI_USER_AGENT = "skol/1.0 (mailto:x@y.z)"',
                 "user_agent: str = 'synoptickeyof.life',",
                 "    user_agent='SKOL-Classifier/1.0',",
                 "_USER_AGENT = (",
                 "headers = {'User-Agent': 'SKOL/1.0'}"):
        assert _LITERAL.search(line), line
    for line in ("user_agent=skol_user_agent(),",
                 "headers['User-Agent'] = self.user_agent",
                 "self.user_agent = user_agent"):
        assert not _LITERAL.search(line), line


@pytest.mark.xfail(
    strict=True,
    reason='two User-Agent lines carry personal addresses; the operator '
           'replaces them (bin/enrich_ann_merged.py, '
           'ingestors/extract_plaintext.py)')
def test_no_other_user_agent_literals() -> None:
    assert _literal_user_agents() == []
