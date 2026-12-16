#!/usr/bin/env python3
"""
Hold a bake-off tool to a VRAM budget smaller than the GPU it runs on.

The OCR bake-off runs on Modal's L40S (48 GB) while the GPU it is
sized for has 24 GB (Trello JnXFTlbK).  Modal sells whole GPUs and has
no VRAM limit of its own, so each tool is capped from inside:

* vLLM (olmOCR) takes ``--gpu-memory-utilization``, a fraction of the
  GPU's total memory covering weights, activations and KV cache:
  ``vram_fraction(limit_gib, total_vram_mib())``.
* PyTorch (Docling, Granite) takes the same fraction through
  ``torch.cuda.set_per_process_memory_fraction``; an allocation past it
  raises an out-of-memory error instead of growing.

Neither cap counts the CUDA context (a few hundred MiB per process), so
nvidia-smi's peak can sit a little above the limit; the runner records
that peak and flags a run that went over (``limit_exceeded``).

Torch is imported only by ``limit_torch_vram``, so the module can be
imported (and tested) without it.
"""

import subprocess
from typing import Any, Optional, Sequence

MIB_PER_GIB = 1024


def total_vram_mib(command: Optional[Sequence[str]] = None) -> float:
    """The first GPU's total memory (nvidia-smi ``memory.total``) in MiB.

    ``command`` replaces the nvidia-smi command line, for tests.
    """
    cmd = list(command) if command is not None else [
        'nvidia-smi', '--query-gpu=memory.total',
        '--format=csv,noheader,nounits']
    done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(done.stdout.strip().splitlines()[0])


def vram_fraction(limit_gib: float, total_mib: float) -> float:
    """``limit_gib`` as a fraction of ``total_mib``, at most 1.0.

    Raises ValueError unless both are positive.
    """
    if limit_gib <= 0 or total_mib <= 0:
        raise ValueError(f'limit {limit_gib} GiB and total {total_mib} MiB '
                         'must be positive')
    return min(1.0, limit_gib * MIB_PER_GIB / total_mib)


def limit_torch_vram(limit_gib: float, total_mib: Optional[float] = None,
                     torch_module: Any = None) -> float:
    """Cap this process's PyTorch allocations on GPU 0 at ``limit_gib``
    and return the fraction set.

    ``total_mib`` defaults to ``total_vram_mib()``; ``torch_module``
    replaces ``torch``, for tests.
    """
    if torch_module is None:
        import torch
        torch_module = torch
    if total_mib is None:
        total_mib = total_vram_mib()
    fraction = vram_fraction(limit_gib, total_mib)
    torch_module.cuda.set_per_process_memory_fraction(fraction, 0)
    return fraction


def limit_exceeded(peak_mib: Optional[float],
                   limit_gib: Optional[float]) -> Optional[bool]:
    """Whether nvidia-smi's ``peak_mib`` went over ``limit_gib``; None
    when there is no limit or no peak."""
    if peak_mib is None or not limit_gib:
        return None
    return peak_mib > limit_gib * MIB_PER_GIB
