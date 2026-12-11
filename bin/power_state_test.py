"""Tests for bin/power_state.py, against a fake sysfs tree."""

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from power_state import power_state  # noqa: E402

pytestmark = pytest.mark.xfail(strict=True,
                               reason='power_state not implemented')


def supply(root: Path, name: str, files: Dict[str, str]) -> None:
    folder = root / 'sys/class/power_supply' / name
    folder.mkdir(parents=True)
    for key, value in files.items():
        (folder / key).write_text(value + '\n')


def legion(root: Path, rapid: Optional[str] = '0',
           profile: Optional[str] = 'performance') -> Path:
    """The Legion's supplies as seen on 2026-12-10, plus a mouse."""
    supply(root, 'ADP0', {'type': 'Mains', 'online': '1'})
    supply(root, 'BAT0', {'type': 'Battery', 'capacity': '99',
                          'status': 'Not charging', 'scope': 'System'})
    supply(root, 'hidpp_battery_1', {'type': 'Battery', 'capacity': '40',
                                     'status': 'Discharging',
                                     'scope': 'Device'})
    supply(root, 'ucsi-source-psy-USBC000:001', {'type': 'USB',
                                                 'online': '0'})
    if rapid is not None:
        path = root / 'sys/bus/platform/drivers/legion/legion/rapidcharge'
        path.parent.mkdir(parents=True)
        path.write_text(rapid + '\n')
    if profile is not None:
        path = root / 'sys/firmware/acpi/platform_profile'
        path.parent.mkdir(parents=True)
        path.write_text(profile + '\n')
    return root


class TestPowerState:
    def test_on_ac_rapid_charge_off(self, tmp_path: Path) -> None:
        assert power_state(legion(tmp_path)) == {
            'ac_online': True, 'battery_percent': 99,
            'battery_status': 'Not charging', 'rapid_charge': False,
            'platform_profile': 'performance'}

    def test_on_battery_with_rapid_charge(self, tmp_path: Path) -> None:
        legion(tmp_path, rapid='1', profile='balanced')
        (tmp_path / 'sys/class/power_supply/ADP0/online').write_text('0\n')
        state = power_state(tmp_path)
        assert state['ac_online'] is False
        assert state['rapid_charge'] is True
        assert state['platform_profile'] == 'balanced'

    def test_peripheral_battery_is_ignored(self, tmp_path: Path) -> None:
        supply(tmp_path, 'hidpp_battery_1', {'type': 'Battery',
                                             'capacity': '40',
                                             'scope': 'Device'})
        state = power_state(tmp_path)
        assert state['battery_percent'] is None
        assert state['battery_status'] is None

    def test_battery_without_scope_counts(self, tmp_path: Path) -> None:
        supply(tmp_path, 'BAT1', {'type': 'Battery', 'capacity': '9',
                                  'status': 'Charging'})
        assert power_state(tmp_path)['battery_percent'] == 9

    def test_not_a_legion(self, tmp_path: Path) -> None:
        legion(tmp_path, rapid=None, profile=None)
        state = power_state(tmp_path)
        assert state['rapid_charge'] is None
        assert state['platform_profile'] is None
        assert state['ac_online'] is True

    def test_nothing_known(self, tmp_path: Path) -> None:
        """A Modal container: no sysfs files at all."""
        assert power_state(tmp_path) == {
            'ac_online': None, 'battery_percent': None,
            'battery_status': None, 'rapid_charge': None,
            'platform_profile': None}

    def test_this_machine_is_json_ready(self) -> None:
        json.dumps(power_state())
