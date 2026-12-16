# Running structure OCR over the corpus

*Trello: https://trello.com/c/8Es69klb (E6-1a-4).  Created 2026-12-11.*
*Parent: [experiment_6_design_and_implementation_plan.md](experiment_6_design_and_implementation_plan.md) §8.1;
engines and readers: [../structure_ocr.md](../structure_ocr.md) §6, §12.*

How `bin/structure_ocr.py` turns every PDF in an ingest database into a
document model, and how the work is split across processes.  The
operator approved the design on 2026-12-11.

## What it produces

There is one record per ingest document in
`skol_exp_experiment6_00_00_documents`, keyed by the ingest document's id
(`ingestors/structure_store.py`).  The `00_00` stage tag follows the
naming in [../couchdbs.md](../couchdbs.md): structure OCR comes before
the annotation stage, `01_00` (operator, 2026-12-11).

* **Fields:**
  * the ingest database it came from;
  * the PDF's attachment digest;
  * the route taken;
  * the classification evidence: pages, scanned pages and the lowest
    scan resolution;
  * the time;
  * any error;
  * once read, the document model's provenance.
* **Attachments:**
  * `document.json`, the document model;
  * the engine's raw output, `docling.json` or `olmocr.json`.

The ingest database is only read.  `article.txt` and everything built
on it are untouched until E6-8 (plan §8.5).

## Two passes

**1. Classify.**  `bin/structure_ocr.py --classify` reads each ingest
document that has an `article.pdf` and records a route:

| Route | When |
|---|---|
| `jats` | `article.xml` is JATS-family (`is_jats_family`).  The PDF is not read; the JATS reader (E6-1b) handles these. |
| `docling` | `ingestors/pdf_kind.py` finds the PDF born digital. |
| `olmocr` | It finds the PDF a scan. |
| `empty` | No page has text or a page-sized image. |
| `error` | The PDF can't be opened. |

* **Cost:** this pass is CPU only and quick (PyMuPDF, no models).
* **What it settles before any engine runs:** the route counts, the
  scan resolutions (§8.12) and the size of the Docling workload, all
  as queries.
* **TaxPub that isn't JATS-family:** it takes the PDF route.  The
  operator noted (2026-12-11) that such documents should probably get
  a reader of their own.

**2. Run an engine.**
`bin/structure_ocr.py --route docling --shard K/N` processes the
documents whose route is `docling` and that fall in shard K of N.

* **Batches:** it copies their PDFs to a work directory in batches of
  `--batch-size` and runs Docling once per batch, so a model load
  serves many documents.  It reads each output with `DoclingReader`,
  saves the result, and deletes the batch's files.
* **olmOCR:** `--route olmocr` works the same way, with
  `OlmocrReader`.

**Re-runs** follow `structure_store.plan`:

* **New, changed or unread document:** run it.  This includes a
  `docling` record from the classify pass, and an `error` from a failed
  run.
* **Unchanged document, new reader version:** re-read the stored raw
  output, without OCR.
* **Unchanged, already read:** skip.
* **`--force`:** always run.

"Changed" compares CouchDB's attachment digest of `article.pdf` (an MD5
that CouchDB computes when the attachment is stored).  A re-run can
therefore tell an unchanged PDF without downloading it.

## Shards

A document's shard is `sha256(doc_id) mod N`.

* **No coordination:** N processes started at once take disjoint sets,
  so two never write the same record.
* **Stable:** the assignment doesn't depend on what else is in the
  database, so a shard rerun later takes the same documents, and
  documents classified meanwhile join a shard without moving others.
* **Balance:** it's even only in expectation.  With thousands of
  documents per shard that is close enough.  Balancing by pages would
  need every process to see the same snapshot.

## Launching

One machine (puchpuchobs: 24 CPUs, 96 GB, an RTX 5090 Laptop GPU with
24 GiB) is driven with GNU parallel, one process per shard:

```sh
bin/structure_ocr.py --classify
parallel -j 6 bin/structure_ocr.py --route docling --vram-limit-gib 4 \
    --shard {}/6 ::: 1 2 3 4 5 6
bin/structure_ocr.py --route olmocr
```

**Run the two engines one after the other:** Docling first, on the
GPU, then olmOCR alone.  The measurements below show why.

* **Docling** reads about 4 times faster with the GPU than without it.
* **olmOCR** takes most of the GPU (`--gpu-memory-utilization`), so
  the two can't share it.  It runs as one process.
* **olmOCR barely notices CPU Docling beside it** (about 8% slower),
  but that Docling runs at a quarter of its GPU speed.

If the two must overlap, run 4 Docling shards with the GPU hidden
(`--docling-device cpu`); 6 is slower than 4 there.

**Each Docling process is held to its VRAM share** by the existing
`--vram-limit-gib`.  The tools enforce their own VRAM budgets;
nothing outside them can.

**Host memory is capped per engine run** (added 2026-12-12).  The
first olmOCR run beside Docling grew vLLM to 37 GiB of host RAM on a
50-scan batch.  Memory use climbed for about half an hour until the
kernel's OOM killer took vLLM, and with it the editor whose memory
group it shared.  So now:

* **Batch size per route:** olmOCR runs 5 scans per batch and Docling
  50 PDFs (`BATCH_SIZES`).  `--batch-size` overrides both.
* **A memory cap per engine run:** each run goes in its own systemd
  user scope, with `MemoryMax` set and swap off.  The defaults are
  8 GiB for Docling (peak about 4.4 GiB a process) and 40 GiB for
  olmOCR (`MEMORY_MAX_GIB`).
  * A run over its cap is killed alone.  Its batch is recorded as
    `error` and retried on the next pass.
  * `--memory-max-gib` overrides the cap.  `0` turns it off, which a
    run without a systemd user session (cron, a service account)
    needs.

The CPU-alongside-olmOCR measurement (2026-12-12) confirmed both
defaults:
* olmOCR's 5-scan batches peaked between 6 and 40 GiB.  The 40 GiB
  peak counts page cache, which the kernel reclaims under the cap; the
  process memory itself topped out at about 34 GiB.  No batch was
  killed.
* Docling batches peaked at 3.9–5.2 GiB.

### Measured so far

Six MycoKeys papers (134 pages), one Docling process, 2026-12-11:

| Docling | Throughput | Resources |
|---|---|---|
| GPU visible | ~157 pages/min | 3.6 GiB VRAM peak; GPU 9% busy on average |
| CPU only | ~33 pages/min | ~7 cores; 4.3 GB RSS peak |

Docling on born-digital PDFs is bound by CPU-side parsing, not by the
GPU, so parallel processes are the lever.

### Docling shards, 2026-12-11 and 2026-12-12

A fixed subset of 178 documents (2,401 pages; every document of 60
pages or fewer from the store), all read with no errors in every setup.
Machine figures include about 14 GiB of baseline use.

| Shards | GPU visible, 4 GiB VRAM cap each, Docling alone | GPU hidden, olmOCR running |
|---|---|---|
| 2 | 1,073 s, 134 pages/min; 4.6 GiB VRAM, 24.5 GiB RAM, CPU 42% busy | 3,208 s, 45 pages/min; 58.7 GiB RAM, CPU 59% busy |
| 4 | 719 s, 200 pages/min; 8.4 GiB VRAM, 32.1 GiB RAM, CPU 71% busy | 2,717 s, 53 pages/min; 61.8 GiB RAM, CPU 84% busy |
| 6 | 654 s, 220 pages/min; 11.8 GiB VRAM, 38.9 GiB RAM, CPU 86% busy | 2,991 s, 48 pages/min; 69.7 GiB RAM, CPU 91% busy |
| 8 (2.5 GiB cap) | 670 s, 215 pages/min; 16.0 GiB VRAM, 46.0 GiB RAM, CPU 93% busy | — |

* **With the GPU, throughput plateaus at about 6 shards** because the
  CPU saturates.  The GPU stays under 20% busy.
* **Without it, 4 shards is the best:** 6 is slower than 4.

### olmOCR, 2026-12-12

58 documents, 4,289 pages, 5 scans per batch, read twice:

* **Beside CPU Docling throughout:** 7,463 s, 34 pages/min.
* **Beside CPU Docling for its first 26 minutes, then alone:** 6,872 s,
  37 pages/min.

olmOCR is bound by the GPU, so Docling on the CPU beside it costs it
little.  The GPU was about 60% busy on average and about 20 GiB of
VRAM was in use throughout.

## Why not Slurm (operator question, 2026-12-11)

Slurm earns its setup with several machines, several users, or jobs
that must outlive a session.  Here there is one machine and one user.
Slurm also needs root-installed daemons (slurmctld, slurmd, munge).

VRAM declared as a GRES would be bookkeeping only: Slurm hands out the
count but doesn't stop a process using more.  The tools' own limits do
the enforcing either way.

The shard command is the unit of work, so moving to Slurm later
changes the launcher only:

```sh
sbatch --array=1-4 --wrap 'bin/structure_ocr.py --route docling --shard ${SLURM_ARRAY_TASK_ID}/4'
```

## Not in this plan

* **The JATS reader:** E6-1b.
* **A reader for TaxPub-like XML that isn't JATS-family:** no card yet.
* **Refetching better page images for low-resolution scans:** §8.12.
  Such scans are routed to olmOCR anyway, and their `min_ppi` is
  recorded.
* **Retiring `article.txt`:** E6-8.
