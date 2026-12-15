"""
The one User-Agent SKOL sends to every external service.

It names the project and gives a contact address, so a site operator
who sees our traffic can tell who we are and reach us::

    SKOL/1.0 (synoptickeyof.life scraper; +https://synoptickeyof.life;
    mailto:piggy@synoptickeyof.life)

The contact address comes from the ``contact`` argument, then the
``SKOL_CONTACT_EMAIL`` environment variable, then DEFAULT_CONTACT.
"""
from __future__ import annotations

import os
import re
from typing import Optional

VERSION = '1.0'

# A plain address: no spaces, control characters, brackets or
# parentheses, exactly one @, a dot in the domain.
_ADDRESS = re.compile(r'^[^\s@<>()]+@[^\s@<>()]+\.[^\s@<>()]+$')
SITE = 'https://synoptickeyof.life'
CONTACT_ENV = 'SKOL_CONTACT_EMAIL'
DEFAULT_CONTACT = 'piggy@synoptickeyof.life'


def skol_user_agent(contact: Optional[str] = None) -> str:
    """SKOL's User-Agent.  ValueError if the contact address is not a
    plain e-mail address (no spaces, control characters or brackets),
    which also keeps the header from being split."""
    if contact is None:
        contact = os.environ.get(CONTACT_ENV) or DEFAULT_CONTACT
    if not (contact.isascii() and contact.isprintable()
            and _ADDRESS.match(contact)):
        raise ValueError(f'not a plain e-mail address: {contact!r}')
    return (f'SKOL/{VERSION} (synoptickeyof.life scraper; +{SITE}; '
            f'mailto:{contact})')
