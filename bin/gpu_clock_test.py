"""Tests for bin/gpu_clock.py."""

import sys
import time
from pathlib import Path
from typing import List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpu_clock import (  # noqa: E402
    QUERY_FIELDS, ClockSample, GpuSampler, max_sm_clock, parse_samples,
    sampler_command, scale_metric, summarize)

# Lines in nvidia-smi's --format=csv,noheader,nounits form, as seen on
# the throttled RTX 5090 on 2026-11-28 (VRAM in MiB).
IDLE = '2026/11/28 21:34:53.195, 187, 405, 77.21, 1, 46, 15, 24463'
BUSY = '2026/11/28 21:35:11.227, 225, 11001, 81.77, 100, 48, 20664, 24463'


def sample(sm: float, utilisation: float,
           vram: float = 1000.0) -> ClockSample:
    return ClockSample('t', sm, 405.0, 80.0, utilisation, 50.0, vram,
                       24463.0)


class TestSamplerCommand:
    def test_queries_the_fields_in_order(self) -> None:
        cmd = sampler_command(500)
        assert cmd[0] == 'nvidia-smi'
        assert f'--query-gpu={",".join(QUERY_FIELDS)}' in cmd
        assert '--format=csv,noheader,nounits' in cmd
        assert '-lms' in cmd
        assert cmd[cmd.index('-lms') + 1] == '500'


class TestParseSamples:
    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_parses_lines(self) -> None:
        samples = parse_samples(f'{IDLE}\n{BUSY}\n')
        assert samples == [
            ClockSample('2026/11/28 21:34:53.195', 187.0, 405.0, 77.21,
                        1.0, 46.0, 15.0, 24463.0),
            ClockSample('2026/11/28 21:35:11.227', 225.0, 11001.0, 81.77,
                        100.0, 48.0, 20664.0, 24463.0),
        ]

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_not_available_becomes_none(self) -> None:
        (s,) = parse_samples('t, 225, 11001, [N/A], 100, [N/A], [N/A], '
                             '[N/A]')
        assert s.power_w is None
        assert s.temperature_c is None
        assert s.vram_used_mib is None
        assert s.vram_total_mib is None

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_queries_vram(self) -> None:
        assert QUERY_FIELDS[-2:] == ('memory.used', 'memory.total')

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_skips_blank_and_truncated_lines(self) -> None:
        assert len(parse_samples(f'\n{BUSY}\n2026/11/28 21:35, 22')) == 1


class TestSummarize:
    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_busy_samples_only(self) -> None:
        summary = summarize([sample(180, 0), sample(225, 100),
                             sample(2400, 90), sample(3000, 49)])
        assert summary.samples == 4
        assert summary.busy_samples == 2
        assert summary.mean_sm_mhz == pytest.approx(1312.5)
        assert summary.min_sm_mhz == 225
        assert summary.max_sm_mhz == 2400

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_threshold_is_inclusive_and_adjustable(self) -> None:
        assert summarize([sample(225, 50)]).busy_samples == 1
        assert summarize([sample(225, 50)],
                         busy_utilisation=60).busy_samples == 0

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_peak_vram_over_all_samples(self) -> None:
        # Operator, 2026-11-30: running out of VRAM can decide the
        # bake-off, so the peak counts idle samples too (a model loads
        # before the GPU gets busy).
        summary = summarize([sample(180, 0, vram=21000),
                             sample(225, 100, vram=20664)])
        assert summary.peak_vram_mib == 21000
        assert summary.vram_total_mib == 24463

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_no_vram_readings(self) -> None:
        s = ClockSample('t', 225, 405, None, 100, None, None, None)
        summary = summarize([s])
        assert summary.peak_vram_mib is None
        assert summary.vram_total_mib is None

    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_no_busy_samples(self) -> None:
        summary = summarize([sample(180, 0)])
        assert summary.busy_samples == 0
        assert summary.mean_sm_mhz is None
        assert summary.min_sm_mhz is None
        assert summary.max_sm_mhz is None


class TestScaleMetric:
    def test_higher_is_better_scales_up(self) -> None:
        # 3.7 pages/min at 225 MHz, expected 2250 MHz -> 37 pages/min.
        assert scale_metric(3.7, 225, 2250, True) == pytest.approx(37.0)

    def test_lower_is_better_scales_down(self) -> None:
        # 1083 s at 225 MHz, expected 2250 MHz -> 108.3 s.
        assert scale_metric(1083, 225, 2250, False) == pytest.approx(108.3)

    def test_same_clock_is_unchanged(self) -> None:
        assert scale_metric(5.0, 2000, 2000, True) == 5.0
        assert scale_metric(5.0, 2000, 2000, False) == 5.0

    @pytest.mark.parametrize('actual,expected', [(0, 2000), (225, 0),
                                                 (-1, 2000)])
    def test_clocks_must_be_positive(self, actual: float,
                                     expected: float) -> None:
        with pytest.raises(ValueError):
            scale_metric(1.0, actual, expected, True)


class TestMaxSmClock:
    def test_reads_the_command_output(self) -> None:
        cmd = [sys.executable, '-c', 'print("3090")']
        assert max_sm_clock(cmd) == 3090.0

    def test_default_command_queries_clocks_max_sm(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[List[str]] = []

        def fake_run(cmd: List[str], **kwargs: object) -> object:
            seen.append(list(cmd))

            class Done:
                stdout = '3090\n'
                returncode = 0
            return Done()

        monkeypatch.setattr('gpu_clock.subprocess.run', fake_run)
        assert max_sm_clock() == 3090.0
        assert seen[0][0] == 'nvidia-smi'
        assert '--query-gpu=clocks.max.sm' in seen[0]


# Prints two samples, then waits to be stopped, as nvidia-smi -lms does.
FAKE_SMI = (
    'import sys, time\n'
    f'print({BUSY!r}); print({BUSY!r}); sys.stdout.flush()\n'
    'time.sleep(60)\n')


class TestGpuSampler:
    @pytest.mark.xfail(strict=True, reason='VRAM fields not implemented yet (Trello JnXFTlbK)')
    def test_records_while_the_block_runs(self, tmp_path: Path) -> None:
        path = tmp_path / 'clock.csv'
        with GpuSampler(path, command=[sys.executable, '-c',
                                       FAKE_SMI]) as sampler:
            deadline = time.time() + 10
            while len(sampler.samples()) < 2 and time.time() < deadline:
                time.sleep(0.05)
        assert len(sampler.samples()) == 2
        assert path.read_text().count('\n') == 2
        summary = sampler.summary()
        assert summary.busy_samples == 2
        assert summary.mean_sm_mhz == 225.0
        assert summary.peak_vram_mib == 20664

    def test_stops_the_process_on_exit(self, tmp_path: Path) -> None:
        sampler = GpuSampler(tmp_path / 'c.csv',
                             command=[sys.executable, '-c', FAKE_SMI])
        started = time.time()
        with sampler:
            pass
        # The fake sleeps 60 s; leaving the block must not wait for it.
        assert time.time() - started < 10

    def test_stops_the_process_when_the_block_raises(
            self, tmp_path: Path) -> None:
        sampler = GpuSampler(tmp_path / 'c.csv',
                             command=[sys.executable, '-c', FAKE_SMI])
        started = time.time()
        with pytest.raises(RuntimeError):
            with sampler:
                raise RuntimeError('tool failed')
        assert time.time() - started < 10
