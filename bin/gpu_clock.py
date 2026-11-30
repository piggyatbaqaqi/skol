#!/usr/bin/env python3
"""
Record the GPU's core clock during a run, and scale a performance
measure to the clock the GPU should have reached.

The bake-off machine's RTX 5090 Laptop GPU is held at 225 MHz by a
faulty power reading (Lenovo service request, 2026-11-29).  Until it is
repaired, every speed measurement carries the clock it ran at, and a
crude estimate of the repaired figure (operator, 2026-11-30)::

    higher is better (pages/min):  value * expected_mhz / actual_mhz
    lower is better (seconds):     value * actual_mhz / expected_mhz

The estimate assumes speed scales with the core clock.  Memory-bound
work scales less, so treat it as an upper bound on the gain.

``GpuSampler`` runs ``nvidia-smi`` in the background, one CSV line per
interval, and summarises the samples taken while the GPU was busy.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, List, Optional, Sequence, Type

# nvidia-smi query fields, in CSV column order.
QUERY_FIELDS = ('timestamp', 'clocks.sm', 'clocks.mem', 'power.draw',
                'utilization.gpu', 'temperature.gpu', 'memory.used',
                'memory.total')
# A sample counts as busy at or above this GPU utilisation (%).
BUSY_UTILISATION = 50


@dataclass
class ClockSample:
    """One nvidia-smi sample."""
    timestamp: str
    sm_mhz: float
    mem_mhz: float
    power_w: Optional[float]
    utilisation: float
    temperature_c: Optional[float]
    vram_used_mib: Optional[float] = None
    vram_total_mib: Optional[float] = None


@dataclass
class ClockSummary:
    """The samples taken while the GPU was busy, summarised.

    ``mean_sm_mhz`` is None when no sample was busy.  The VRAM figures
    cover every sample (a model loads before the GPU is busy) and are
    None when nvidia-smi reported none.
    """
    samples: int
    busy_samples: int
    mean_sm_mhz: Optional[float]
    min_sm_mhz: Optional[float]
    max_sm_mhz: Optional[float]
    peak_vram_mib: Optional[float] = None
    vram_total_mib: Optional[float] = None


def sampler_command(interval_ms: int) -> List[str]:
    """The nvidia-smi command line that prints one CSV sample per
    ``interval_ms`` (no header, no units)."""
    return ['nvidia-smi', f'--query-gpu={",".join(QUERY_FIELDS)}',
            '--format=csv,noheader,nounits', '-lms', str(interval_ms)]


def _optional_float(field: str) -> Optional[float]:
    """A number, or None for nvidia-smi's ``[N/A]``."""
    try:
        return float(field)
    except ValueError:
        return None


def parse_samples(csv_text: str) -> List[ClockSample]:
    """Parse nvidia-smi's ``--format=csv,noheader,nounits`` lines.

    Blank lines and lines with the wrong number of fields are skipped
    (the last line may be cut short when the sampler is stopped);
    ``[N/A]`` power, temperature or memory becomes None.
    """
    samples: List[ClockSample] = []
    for line in csv_text.splitlines():
        fields = [f.strip() for f in line.split(',')]
        if len(fields) != len(QUERY_FIELDS):
            continue
        timestamp, sm, mem, power, util, temp, used, total = fields
        try:
            samples.append(ClockSample(
                timestamp, float(sm), float(mem), _optional_float(power),
                float(util), _optional_float(temp), _optional_float(used),
                _optional_float(total)))
        except ValueError:
            continue
    return samples


def summarize(samples: Sequence[ClockSample],
              busy_utilisation: float = BUSY_UTILISATION) -> ClockSummary:
    """Summarise the core clock over the busy samples."""
    used = [s.vram_used_mib for s in samples if s.vram_used_mib is not None]
    total = [s.vram_total_mib for s in samples
             if s.vram_total_mib is not None]
    peak = max(used) if used else None
    capacity = max(total) if total else None
    busy = [s.sm_mhz for s in samples if s.utilisation >= busy_utilisation]
    if not busy:
        return ClockSummary(len(samples), 0, None, None, None, peak,
                            capacity)
    return ClockSummary(len(samples), len(busy), sum(busy) / len(busy),
                        min(busy), max(busy), peak, capacity)


def scale_metric(value: float, actual_mhz: float, expected_mhz: float,
                 higher_is_better: bool) -> float:
    """Estimate ``value`` at ``expected_mhz`` (see the module docstring).

    Raises ValueError unless both clocks are positive.
    """
    if actual_mhz <= 0 or expected_mhz <= 0:
        raise ValueError(
            f'clocks must be positive: actual {actual_mhz}, '
            f'expected {expected_mhz}')
    if higher_is_better:
        return value * expected_mhz / actual_mhz
    return value * actual_mhz / expected_mhz


def max_sm_clock(command: Optional[Sequence[str]] = None) -> float:
    """The GPU's rated maximum core clock (``clocks.max.sm``) in MHz.

    ``command`` replaces the nvidia-smi command line, for tests.
    """
    cmd = list(command) if command is not None else [
        'nvidia-smi', '--query-gpu=clocks.max.sm',
        '--format=csv,noheader,nounits']
    done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(done.stdout.strip().splitlines()[0])


class GpuSampler:
    """Sample the GPU into ``path`` while the ``with`` block runs.

    ``command`` replaces the nvidia-smi command line, for tests; it
    must print CSV lines in ``QUERY_FIELDS`` order until terminated.
    """

    path: Path
    command: List[str]
    _process: Optional['subprocess.Popen[bytes]']
    _out: Optional[IO[bytes]]

    def __init__(self, path: Path, interval_ms: int = 1000,
                 command: Optional[Sequence[str]] = None) -> None:
        self.path = Path(path)
        self.command = (list(command) if command is not None
                        else sampler_command(interval_ms))
        self._process = None
        self._out = None

    def __enter__(self) -> 'GpuSampler':
        self._out = open(self.path, 'wb')
        self._process = subprocess.Popen(
            self.command, stdout=self._out, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, exc_type: Optional[Type[BaseException]],
                 exc: Optional[BaseException],
                 traceback: Optional[TracebackType]) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        if self._out is not None:
            self._out.close()
            self._out = None

    def samples(self) -> List[ClockSample]:
        """The samples written so far."""
        if not self.path.exists():
            return []
        return parse_samples(self.path.read_text(errors='replace'))

    def summary(self) -> ClockSummary:
        """``summarize(self.samples())``."""
        return summarize(self.samples())
