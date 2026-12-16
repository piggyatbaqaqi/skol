# Running the OCR bake-off on Modal

Trello JnXFTlbK.  `bin/ocr_bakeoff_modal.py` runs `bin/ocr_bakeoff_run.py`
on a rented Modal GPU instead of the bake-off machine's RTX 5090 Laptop GPU.
Use it when that machine is unavailable, or from a laptop without an NVIDIA
GPU: the runner needs `nvidia-smi` for every configuration except
`baseline`.

## Running it

One-time setup on the machine you run from:

```bash
pip install modal          # in the env you run bin/ scripts from
modal token new            # writes ~/.modal.toml; never commit it
```

A run:

```bash
PYTHONPATH=.:bin python bin/ocr_bakeoff_modal.py \
    --manifest /data/skol/ocr-bakeoff/smoke/manifest.json \
    --config baseline docling olmocr granite \
    --runs-dir /data/skol/ocr-bakeoff/smoke/runs
```

Each new batch is downloaded to `--runs-dir/<start time>/`, the same layout
a local run writes: `batch.json`, and per configuration `run.json`,
`scores.json`, `gpu.csv`, `tool.log` and the outputs.  The one difference is
that the paths in `batch.json` and `run.json` (`manifest`) are the
container's: `/data/inputs/<name>/manifest.json`.

Options:

| Option | Default | Meaning |
|---|---|---|
| `--gpu` | `L40S` | Modal GPU type. |
| `--vram-limit-gib` | `22` | VRAM cap per tool; `0` for none. |
| `--expected-sm-clock` | remote GPU's rated maximum | MHz to scale speeds to. |
| `--timeout-minutes` | `180` | The GPU container is stopped after this. |
| `--cpu` | `8` | CPU cores reserved; also the tools' `OMP_NUM_THREADS`. |
| `--detach` / `--no-detach` | detached | Whether the run outlives this client. |
| `--fetch` | off | Run nothing; download finished batches. |
| `--name` | manifest directory's name | The run's folder on the Volume. |

## Detached runs and `--fetch`

The app runs detached: if the client loses its connection (or is
interrupted), the container carries on until the runner finishes or
`--timeout-minutes` passes, and the batch stays on the Volume.  The
client prints the call's id; `modal app stop` stops a run you no longer
want.

When the runner finishes, the container writes `modal_done.json`
(`{"returncode": N}`) into each batch it made.  To collect batches
after a disconnect, repeat the command with `--fetch` (`--config` may
then be left out):

```bash
PYTHONPATH=.:bin python bin/ocr_bakeoff_modal.py \
    --manifest /data/skol/ocr-bakeoff/smoke/manifest.json \
    --runs-dir /data/skol/ocr-bakeoff/smoke/runs --fetch
```

It downloads every finished batch not yet in `--runs-dir`, and names
the unfinished ones (still running, or stopped before they finished;
those are never downloaded).  A normal run downloads the same way when it
ends, so it also collects a batch an earlier run left behind.  `--fetch`
exits 1 if a batch it downloaded has a non-zero runner returncode.

## CPU

Docling OCRs a scan with Tesseract, which runs on the CPU only (the
born-digital PDFs keep their text layer; Docling's automatic engine
choice, RapidOCR on the bake-off machine, OCRs only their images).
Modal's default reservation is a fraction of a core, and the first smoke
run used about 1.2 cores, so the container reserves `--cpu` cores (8 by
default, roughly the bake-off machine's mix of 12 fast and slow cores)
and sets `OMP_NUM_THREADS` to match, which Docling and Tesseract read.
Docling gives Tesseract one page at a time, so expect less than a
linear speed-up.  Each core costs about $0.047 an hour.

## What runs where

1. The manifest and the files it names (PDFs, TaxPub XML, baseline text)
   are uploaded to the Modal Volume `skol-ocr-bakeoff`, under
   `inputs/<name>/`, keeping the manifest directory's layout.  Every file
   must be inside that directory.
2. One GPU container starts from an image built from
   `ocr_bakeoff_modal.build_image`:
   * Debian, Python 3.14, PyMuPDF: the runner itself.
   * `/opt/envs/docling3.14` and `/opt/envs/olmocr3.13`: uv venvs named
     after the local conda envs.  The runner is given
     `--env-root /opt/envs`, so it calls `/opt/envs/<env>/bin/python`
     instead of `conda run -n <env>`.
   * Tesseract with `eng`, `lat`, `fra` and `deu`, poppler, and the fonts olmOCR asks for.
   * `bin/`, `treatments_to_structured/` and `skol_share.py` from your
     checkout, without tests, added when the container starts.  Editing
     the source does not rebuild the image.
3. The runner writes its batch to `runs/<name>/<start time>/` on the
   Volume, timing each tool and sampling `nvidia-smi` as it does locally.
4. The new batches are downloaded.

Model weights (Hugging Face, including Docling's layout and table models)
and vLLM's compile cache are kept on a second Volume,
`skol-ocr-bakeoff-cache`, so they are downloaded once.  Nothing may write
to `/cache` while the image is built: Modal will not mount a Volume on a
non-empty path.  (`XDG_CACHE_HOME` once pointed there, and Modal's own
build step filled it with uv's cache.)

The function is sent to Modal serialized, so your local Python must match
the image's (3.14, `DRIVER_PYTHON`).

## The VRAM cap

The default GPU, an L40S, has 48 GB.  The bake-off is sized for a 24 GB
card, so each tool is held to 22 GiB.  Modal rents whole GPUs and has no
VRAM limit of its own, so each tool is capped from inside (`bin/vram_limit.py`):

* **olmOCR (vLLM)**: `--gpu-memory-utilization`, a fraction of the GPU's
  total memory covering weights, activations and KV cache:
  22 GiB / 46068 MiB ≈ 0.489 on an L40S.
* **Docling (PyTorch)**: `torch.cuda.set_per_process_memory_fraction` with
  the same fraction.  An allocation past it fails with an out-of-memory
  error instead of growing.
* **Granite Docling V2 (Transformers)**: no cap.  It runs in the
  `docling3.14` venv and uses about 5 GiB, well inside the budget; a
  peak over it is still flagged in `run.json`.

Neither cap counts the CUDA context (a few hundred MiB per process), so
`nvidia-smi`'s peak can be a little over the limit.  `run.json` records
`vram_limit_gib` and `vram_limit_exceeded` (the sampled peak against the
limit); `batch.json` records the limit and the GPU's total.  The local
runner takes the same `--vram-limit-gib`; it is off unless given.

## Comparing with local runs

Speeds are the L40S's, not the bake-off machine's, and `est_*` figures
are scaled to the L40S's rated clock.  Compare a Modal run's speed with
other Modal runs.  Quality scores do not depend on the GPU.

## Summarising batches

`bin/ocr_bakeoff_summary.py` turns one or more downloaded batches into a
single table, one column per configuration:

```
R=/data/skol/ocr-bakeoff/round100
PYTHONPATH=.:bin python bin/ocr_bakeoff_summary.py \
    $R/runs/20261204T213120 \
    $R/runs-granite-pilot/20261204T213056 \
    $R/runs-granite-6to25/20261204T221142        # --format json
```

* Batches of the same configuration are merged (the Granite pilot and
  the 6–25 run make one 25-document Granite run); a document scored twice
  for one configuration is an error.
* Configurations are compared only on the documents **all** of them
  scored; the first line says how many.  To report a subset of the
  configurations on more documents, name fewer batches.
* Count measures are pooled (found summed over total summed), so large
  documents weigh more; paragraph-pair order and word precision/recall
  are per-document means.  A measure no document has prints as `–`.
* Pages/min covers every page a configuration ran, shared documents or
  not; the baseline is untimed.

## Not covered

* The tool packages are not pinned (see `ENVS`); a later image build can
  pick up newer Docling or olmOCR releases.  `run.json` does not record
  package versions.
