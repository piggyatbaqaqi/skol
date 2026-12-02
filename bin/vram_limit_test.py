"""Tests for bin/vram_limit.py.  No GPU, nvidia-smi or torch is used."""

import subprocess
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vram_limit import (  # noqa: E402
    MIB_PER_GIB, limit_exceeded, limit_torch_vram, total_vram_mib,
    vram_fraction)

# An L40S as nvidia-smi reports it.
L40S_MIB = 46068.0


class FakeCuda:
    """torch.cuda stand-in recording set_per_process_memory_fraction."""

    def __init__(self) -> None:
        self.calls: List[Tuple[float, int]] = []

    def set_per_process_memory_fraction(self, fraction: float,
                                        device: int = 0) -> None:
        self.calls.append((fraction, device))


class FakeTorch:
    def __init__(self) -> None:
        self.cuda = FakeCuda()


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestTotalVram:
    def test_first_gpu(self) -> None:
        assert total_vram_mib(['printf', '46068\n24463\n']) == L40S_MIB

    def test_nvidia_smi_failure_raises(self) -> None:
        with pytest.raises(subprocess.CalledProcessError):
            total_vram_mib(['false'])


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestVramFraction:
    def test_22_gib_of_an_l40s(self) -> None:
        assert vram_fraction(22.0, L40S_MIB) == pytest.approx(
            22 * MIB_PER_GIB / L40S_MIB)
        assert 0.48 < vram_fraction(22.0, L40S_MIB) < 0.49

    def test_capped_at_the_whole_gpu(self) -> None:
        assert vram_fraction(64.0, L40S_MIB) == 1.0

    @pytest.mark.parametrize('limit,total', [(0.0, L40S_MIB), (-1.0, L40S_MIB),
                                             (22.0, 0.0)])
    def test_rejects_non_positive(self, limit: float, total: float) -> None:
        with pytest.raises(ValueError):
            vram_fraction(limit, total)


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestLimitTorchVram:
    def test_sets_the_fraction_on_gpu_0(self) -> None:
        torch = FakeTorch()
        fraction = limit_torch_vram(22.0, L40S_MIB, torch_module=torch)
        assert fraction == vram_fraction(22.0, L40S_MIB)
        assert torch.cuda.calls == [(fraction, 0)]

    def test_total_defaults_to_nvidia_smi(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[Any] = []

        def fake_total(command: Any = None) -> float:
            asked.append(command)
            return 24463.0
        monkeypatch.setattr('vram_limit.total_vram_mib', fake_total)
        torch = FakeTorch()
        fraction = limit_torch_vram(22.0, torch_module=torch)
        assert asked == [None]
        assert fraction == vram_fraction(22.0, 24463.0)


@pytest.mark.xfail(strict=True, reason='skeleton')
class TestLimitExceeded:
    def test_under_and_over(self) -> None:
        assert limit_exceeded(20000.0, 22.0) is False
        assert limit_exceeded(22 * MIB_PER_GIB, 22.0) is False
        assert limit_exceeded(22 * MIB_PER_GIB + 1, 22.0) is True

    def test_unknown_without_a_limit_or_a_peak(self) -> None:
        assert limit_exceeded(20000.0, None) is None
        assert limit_exceeded(None, 22.0) is None
