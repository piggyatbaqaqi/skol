"""
The machine's power state, for the OCR bake-off's run.json (Trello
JnXFTlbK).

GPU throughput on the Legion laptop depends on it: on battery the GPU
is capped at 60 W, and while Rapid Charge fast-charges the battery at
55 W, against 175 W on AC with Rapid Charge off (measured 2026-12-09).
``power_state`` reads it from sysfs; on a machine without these files
(Modal) every field is None.
"""

from pathlib import Path
from typing import Any, Dict, Optional

# Lenovo Legion's legion-laptop driver.
RAPID_CHARGE = 'sys/bus/platform/drivers/legion/legion/rapidcharge'
PLATFORM_PROFILE = 'sys/firmware/acpi/platform_profile'
POWER_SUPPLY = 'sys/class/power_supply'


def power_state(sys_root: Path = Path('/')) -> Dict[str, Any]:
    """``ac_online`` (bool), ``battery_percent`` (int),
    ``battery_status`` (str, as the kernel says it), ``rapid_charge``
    (bool) and ``platform_profile`` (str), each None when unknown.

    AC is a ``Mains`` power supply; the battery is a ``Battery`` that
    is not a peripheral's (``scope`` ``Device``, e.g. a mouse)."""
    root = Path(sys_root)
    state: Dict[str, Any] = {
        'ac_online': None, 'battery_percent': None, 'battery_status': None,
        'rapid_charge': None, 'platform_profile': None}
    supplies = root / POWER_SUPPLY
    for folder in sorted(supplies.iterdir()) if supplies.is_dir() else []:
        kind = _read(folder / 'type')
        if kind == 'Mains':
            online = _read(folder / 'online')
            if online is not None and state['ac_online'] is not True:
                state['ac_online'] = online == '1'
        elif (kind == 'Battery' and _read(folder / 'scope') != 'Device'
              and state['battery_percent'] is None):
            capacity = _read(folder / 'capacity')
            state['battery_percent'] = (
                int(capacity) if capacity is not None else None)
            state['battery_status'] = _read(folder / 'status')
    rapid = _read(root / RAPID_CHARGE)
    if rapid is not None:
        state['rapid_charge'] = rapid == '1'
    state['platform_profile'] = _read(root / PLATFORM_PROFILE)
    return state


def _read(path: Path) -> Optional[str]:
    """The stripped contents of a sysfs file, None if unreadable."""
    try:
        return path.read_text(encoding='utf-8').strip()
    except OSError:
        return None
