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

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import List, Optional, Sequence, Type

# nvidia-smi query fields, in CSV column order.
QUERY_FIELDS = ('timestamp', 'clocks.sm', 'clocks.mem', 'power.draw',
                'utilization.gpu', 'temperature.gpu')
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


@dataclass
class ClockSummary:
    """The samples taken while the GPU was busy, summarised.

    ``mean_sm_mhz`` is None when no sample was busy.
    """
    samples: int
    busy_samples: int
    mean_sm_mhz: Optional[float]
    min_sm_mhz: Optional[float]
    max_sm_mhz: Optional[float]


def sampler_command(interval_ms: int) -> List[str]:
    """The nvidia-smi command line that prints one CSV sample per
    ``interval_ms`` (no header, no units)."""
    raise NotImplementedError


def parse_samples(csv_text: str) -> List[ClockSample]:
    """Parse nvidia-smi's ``--format=csv,noheader,nounits`` lines.

    Blank lines and lines with the wrong number of fields are skipped
    (the last line may be cut short when the sampler is stopped);
    ``[N/A]`` power or temperature becomes None.
    """
    raise NotImplementedError


def summarize(samples: Sequence[ClockSample],
              busy_utilisation: float = BUSY_UTILISATION) -> ClockSummary:
    """Summarise the core clock over the busy samples."""
    raise NotImplementedError


def scale_metric(value: float, actual_mhz: float, expected_mhz: float,
                 higher_is_better: bool) -> float:
    """Estimate ``value`` at ``expected_mhz`` (see the module docstring).

    Raises ValueError unless both clocks are positive.
    """
    raise NotImplementedError


def max_sm_clock(command: Optional[Sequence[str]] = None) -> float:
    """The GPU's rated maximum core clock (``clocks.max.sm``) in MHz.

    ``command`` replaces the nvidia-smi command line, for tests.
    """
    raise NotImplementedError


class GpuSampler:
    """Sample the GPU into ``path`` while the ``with`` block runs.

    ``command`` replaces the nvidia-smi command line, for tests; it
    must print CSV lines in ``QUERY_FIELDS`` order until terminated.
    """

    def __init__(self, path: Path, interval_ms: int = 1000,
                 command: Optional[Sequence[str]] = None) -> None:
        raise NotImplementedError

    def __enter__(self) -> 'GpuSampler':
        raise NotImplementedError

    def __exit__(self, exc_type: Optional[Type[BaseException]],
                 exc: Optional[BaseException],
                 traceback: Optional[TracebackType]) -> None:
        raise NotImplementedError

    def samples(self) -> List[ClockSample]:
        """The samples written so far."""
        raise NotImplementedError

    def summary(self) -> ClockSummary:
        """``summarize(self.samples())``."""
        raise NotImplementedError
