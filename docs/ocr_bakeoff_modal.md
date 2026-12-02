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
    --config baseline docling olmocr \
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
| `--name` | manifest directory's name | The run's folder on the Volume. |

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

Neither cap counts the CUDA context (a few hundred MiB per process), so
`nvidia-smi`'s peak can be a little over the limit.  `run.json` records
`vram_limit_gib` and `vram_limit_exceeded` (the sampled peak against the
limit); `batch.json` records the limit and the GPU's total.  The local
runner takes the same `--vram-limit-gib`; it is off unless given.

## Comparing with local runs

Speeds are the L40S's, not the bake-off machine's, and `est_*` figures
are scaled to the L40S's rated clock.  Compare a Modal run's speed with
other Modal runs.  Quality scores do not depend on the GPU.

## Not covered

* Granite Docling V2 (`bin/ocr_bakeoff_granite.py`) is not a runner
  configuration yet, so it does not run here.
* The tool packages are not pinned (see `ENVS`); a later image build can
  pick up newer Docling or olmOCR releases.  `run.json` does not record
  package versions.
