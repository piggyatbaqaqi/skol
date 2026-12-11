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
from typing import Any, Dict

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
    raise NotImplementedError
