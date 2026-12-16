"""pytest configuration for the Django suite: the same network guard
``manage.py test`` gets from NetworkGuardRunner (see
../pytest_network_guard.py)."""
import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parent.parent)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

pytest_plugins = ['pytest_network_guard']
