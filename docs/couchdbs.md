# CouchDB Databases

A reference for every CouchDB database in the SKOL local CouchDB instance —
where it comes from, what it's for, and which other databases / experiments
it is tied to.  Inventory is as of 2026-05-19 from `localhost:5984`; doc
counts and sizes shift over time but the role of each DB is durable.

Whenever a new database is added, update the relevant section below.  (See
`CLAUDE.md` — `Whenever we create a new CouchDB database, please update
docs/couchdbs.md`.)

## 2026-06-10 rename pass — in progress

Per the cleanup pass settled in
[skol-db-naming-cleanup.md](skol-db-naming-cleanup.md), every
per-experiment DB is being renamed to a stage-tagged shape:

| Old role                       | New role                                   |
|--------------------------------|--------------------------------------------|
| `skol_exp_<X>_ann`             | `skol_exp_<X>_01_00_ann`                   |
| `skol_exp_<X>_ann_eval`        | `skol_exp_<X>_01_00_ann_eval`              |
| `skol_exp_<X>_taxa`            | `skol_exp_<X>_02_00_treatments_prose`      |
| `skol_exp_<X>_treatments`      | `skol_exp_<X>_02_00_treatments_prose`      |
| `skol_exp_<X>_taxa_full`       | `skol_exp_<X>_03_00_treatments_structured` |
| `skol_exp_<X>_treatments_full` | `skol_exp_<X>_03_00_treatments_structured` |

Stage tags cluster per-experiment DBs in `_all_dbs` listings AND
sort them in pipeline order within each experiment.  The role
names (`treatments_prose` / `treatments_structured`) replace
the prior `treatments` / `treatments_full` pair.  An `_eval`-
suffixed sibling exists for every per-experiment DB so eval
predictions cannot poison production data the search UI reads.

A `treatments_structured` document has the same `_id` as the
`treatments_prose` document it was translated from, so the JSON Features
tab finds it by the prose `_id` and `--skip-existing` compares source
`_id`s.  Before 2026-11-12 it was named by a hash of the treatment name
plus description-and-diagnosis text, which never matched;
`fixes/rekey_structured_treatments.py --experiment <X>` renames those.

**Canonical fields (P2a, 2026-11-18; no new database).**  The pipeline
step `canonicalize_json` (`bin/canonicalize_json.py`) adds, beside the
untouched `json_annotated`:

* `json_canonical`: the same JSON with keys renamed by the synonym map
  and written in the spelling table's form
  (`treatments_to_structured/vocab_canonical.py`).  The menus read it.
* `canonical_edits`: one entry per changed key, `{path, from, to, rule,
  folds}` (rule `synonym` or `spelling`), plus `{path, from: [...], to,
  rule: "merge"}` where keys collided.
* `canonical_map_version`: `{synonyms, spellings}`, the blob hashes of
  the map files used.  It must equal the experiment record's
  `vocab_canonical` pin.
* `canonical_source`: a hash of the `json_annotated` it was made from,
  so a re-extraction makes the document stale.

See `docs/plans/vocab-tree-narrowing.md`, Decisions for P2a.

Shared DBs (no `_exp_` prefix) stay role-named with no stage
tag — they sort outside the per-experiment grouping naturally.

The legacy per-experiment DBs (e.g. `skol_exp_production_v4_ann_combined`)
remain in place during the transition window so in-flight code that
still reads them keeps working.  They'll be dropped in a follow-up
pass once every consumer is verified on the new names.

## At a glance

| DB | Docs | Size | Role |
|---|---:|---:|---|
| **Source / ingest** | | | |
| `skol_dev` | 49,368 | 149.1 GB | _(Count and size as of 2026-12-02, production.)_ Primary ingest database. Article metadata plus `article.txt` and `article.pdf` attachments. `article.txt` files are extracted from `article.pdf` either directly or via OCR. Some articles have only `article.xml` which are JATS XML TaxPub.  On 2026-12-02, 2,335 docs carried both `article.pdf` and `article.xml`: 1,274 are TaxPub by `ingestors.xml_formats.detect` (only 212 of them said so in `xml_format`; 1,062 were stored as `jats`, and 150 of those had `is_taxpub: false`), and 1,061 had no `xml_format` and hold Internet Archive DjVuXML, the OCR text layer of a scan, not publisher markup. **Corrected 2026-12-04** by `fixes/backfill_jats_flags.py` (2,343 documents): the 1,062 now carry `xml_format: taxpub`, the DjVuXML ones `xml_format: djvu` with `is_jats: false` (identified by an Internet Archive `xml_url` ending `_djvu.xml`), and 370 more documents carry `is_taxpub: true`, including 220 JATS articles with `sec-type="taxon-treatment"` sections. One `article.xml` (`30ede122-d82d-553b-b2a2-eb16d45e6bc4`) is an XHTML landing page and has no format. The Internet Archive ingestor does not yet set these fields at ingest (Trello #502).|
| `skol_plazi_treatments_inbound` | 6,617 | 110 MB | _(Count and size as of 2026-12-15, local; not yet replicated to production.)_ Plazi's GG-XML treatments of articles in `skol_dev`: a *reading* of those articles, not a source (operator, 2026-12-14; `docs/plans/gg-xml-target.md` §2.5). One document per treatment, keyed by Plazi treatment ID, with `treatment.xml` attached: 6,600 treatments and 17 identification keys (Plazi `docType="key"`). Fields `doc_type` (`treatment` or `key`), `doi`, `ingest_ids`, `master_doc_id`, `doc_version`, `update_time`, `checkin_user`, `xml_doi`, `route` (`pensoft` or `curated`), `approved_facets`, `xml_digest`, `url`, `fetched_at`, `source`. A failed fetch is an `error` record, or `last_error` on a good one. Written by `bin/fetch_plazi_treatments.py` (GG-1) from the `plazi.uuids` stamps; production runs are the operator's. Its counterpart `skol_plazi_treatments_outbound` (treatments SKOL would push to Plazi) does not exist yet. |
| **Training corpora** | | | |
| `skol_training` | 190 | 6.8 GB | Hand-curated training set. Each doc carries `article.txt`, `article.pdf`, and a hand-edited `article.txt.ann`. `skol_dev_id` cross-links to the matching ingest doc. |
| `skol_training_v2` | 190 | 0.2 MB | New hand-labelled training dataset. CouchDB-replicated from `skol_ann_merged` on 2026-05-19 to serve as the v2 training source. Each doc carries `is_golden`, `publication_metadata`, and (by design) only `*.ann` attachments — `article.txt` and `article.pdf` live in `skol_dev`. Doc ids are `skol_training` ids, not `skol_dev` ids. 81,949 spans in 18 labels; this vocabulary is label set **hand-v2** (Experiment 6, E6-0a, 2026-12-17). Provenance: `skol_training` → brat review → `skol_ann_reviewed` → `fixes/merge_yedda.py` → `skol_ann_merged` → hand pass → `~/lab/skol/skol_ann_merged_processed/` → here. The raw `data/annotated` files are **hand-v1**, a frozen archive. |
| `skol_training_taxpub_v1` | 1,743 | 156.6 MB | JATS/TaxPub-derived training corpus for the `taxpub_v1*` family of experiments. One `article.txt.ann` per doc, plus bibliographic metadata (`doi`, `title`, `authors`). 8-tag schema (includes deprecated `Holotype`); pre-Step-2-converter. |
| `skol_training_taxpub_v2` | 1,743 | _(varies)_ | Post-Step-2-converter regeneration of `skol_training_taxpub_v1` over the **same** 1,743 source IDs in `skol_dev`. 14-tag schema: drops `Holotype` (folded into `Type-designation`), adds `Materials-examined` / `Biology` / `Type-designation` / `Diagnosis` / `Materials-and-methods` / `Bibliography` / `Phylogeny`, and promotes intra-treatment catch-all `Misc-exposition` → `Notes` (per Step 2.C of [golden_v2_plan.md](golden_v2_plan.md)). Source of the JATS-only and combined `production_v3_*` baselines ([production_v3_plan.md](production_v3_plan.md)). |
| `skol_training_v2_no_golden` | 160 | _(varies)_ | `skol_training_v2` with the 30 docs in `skol_golden_ann_hand_v2` removed (190 − 30 = 160). Built by `bin/build_no_golden_training_db.py`. Training corpus for `production_v3_hand` — guarantees zero overlap with the v2 hand golden evaluation set ([production_v3_plan.md](production_v3_plan.md), Step 2.C). |
| `skol_training_taxpub_v2_no_golden` | 1,724 | _(varies)_ | `skol_training_taxpub_v2` with the 19 docs in `skol_golden_ann_jats_v2` removed (1,743 − 19 = 1,724). Built by `bin/build_no_golden_training_db.py`. Training corpus for `production_v3_jats` — closes the pre-existing 19-doc contamination in `skol_training_taxpub_v1` that inflated `jats_v2`'s Step-5 F1 ([production_v3_plan.md](production_v3_plan.md), Step 2.D). |
| `skol_training_v3_combined_no_golden` | 1,884 | _(varies)_ | Union of `skol_training_v2_no_golden` (160 hand-annotated) and `skol_training_taxpub_v2_no_golden` (1,724 JATS-derived). Doc-IDs are disjoint by construction (`hand ∩ JATS = 0`); the build script enforces this with a hard error on collision. Built by `bin/build_combined_training_db.py`. Training corpus for `production_v3_full` ([production_v3_plan.md](production_v3_plan.md), Step 2.E). |
| `skol_training_llm_stage` | 180 | 5.3 MB | Staging area for `bin/llm_relabel.py`. Source DB recorded in `source_db`, change list in `changes.json` alongside the relabelled `article.txt.ann`. |
| `skol_label_store` | _(empty)_ | _(varies)_ | The label store (Experiment 6, E6-3b-3, [0XuewG4o](https://trello.com/c/0XuewG4o); `ingestors/label_store.py`). Labels on document-model blocks, kept apart from the documents: one record per document, origin, label-set version and layer, id `<ingest id>:<origin>:<label set>:<layer>`, plus a `review` record per document for blocks the transfer could not label. A label names its block by index and text digest. Each record carries the source file's sha256 and the structure record (`skol_exp_experiment6_00_00_documents`) it was transferred onto. Written by `bin/import_hand_labels.py` from the corrected hand-v2 files in `~/lab/skol/skol_ann_merged_processed/`, which are a frozen archive after the import; edits happen here. The published copy: production gets it by replication. `skol_training_v2` and its copies are not edited, so existing experiments still describe their models. |
| **Annotation review pipeline** (training-doc lineage) | | | |
| `skol_ann_reviewed` | 190 | 13.5 MB | Human-reviewed YEDDA annotations. Output of the brat round-trip on `skol_training`. |
| `skol_ann_fixed` | 190 | 22.4 MB | Output of `fixes/fix_missing_yedda.py` — gap-filling and page-marker recovery on the `_reviewed` `.ann`s. |
| `skol_ann_merged` | 190 | 980.5 MB | Output of `fixes/merge_yedda.py` followed by `bin/enrich_ann_merged.py`. Merges human-reviewed labels onto the new OCR text from `skol_training`, then enriches with Crossref publication metadata + `is_golden` flag + copied `article.txt`/`article.pdf` attachments. I then ran a hand-annotation process and overwrote `skol_ann_merged` with the full annotated records. |
| `skol_staging` | 190 | 23.3 MB | Output of `bin/llm_relabel.py` running against `skol_training`. Same shape as `skol_training_llm_stage`. |
| **Golden / evaluation** | | | |
| `skol_golden` | 105 | 1.0 GB | 105 curated articles + `article.txt`/`article.pdf` (and `article.xml` where JATS exists). The union of all golden sources. Built by `bin/curate_golden_dataset.py`. |
| `skol_golden_ann_hand` | 30 | 4.6 MB | 30 hand-annotated `.txt.ann` (gold standard). Sourced from `skol_training`. |
| `skol_golden_ann_jats` | 75 | 6.7 MB | 75 JATS-derived `.txt.ann` (silver standard). Sourced from articles with TaxPub markup. |
| `skol_golden_v2` | 105 | _(varies)_ | v2 union database — same 105 article IDs as `skol_golden` (v1↔v2 set parity). Built by `bin/curate_golden_dataset.py --version v2 --reuse-ids-from skol_golden`. |
| `skol_golden_ann_hand_v2` | 30 | _(varies)_ | v2 hand-annotated `.ann`. Sourced from `skol_training_v2` after uploading 190 hand-annotated `.ann` files from `~/lab/skol/skol_ann_merged_processed/` (matches v1's 30-doc hand set). |
| `skol_golden_ann_jats_v2` | 75 | _(varies)_ | v2 JATS-derived `.ann`. Regenerated with the post-Step-2 `bin/jats_to_yedda.py` (now emits `Materials-and-methods` + intra-treatment `Notes`). |
| **Treatments (post-Step-3 rename)** | | | |
| `skol_treatments_dev` | 25,420 | 190.5 MB | Primary treatments database. Output of `bin/extract_treatments_to_couchdb.py` against `skol_dev`. Step-3-dev rename of `skol_taxa_dev`; each document's nomenclature field renamed `taxon` → `treatment`. |
| `skol_treatments_full_dev` | 12,302 | 51.9 MB | Treatments enriched with `json_annotated` (structured JSON via `bin/treatments_to_json.py`). Step-3-dev rename of `skol_taxa_full_dev`. |
| `skol_treatments_taxpub_v1_dev` | 43,046 | 261.9 MB | Treatments for the `taxpub_v1*` experiments. Step-3-dev rename of `skol_taxa_taxpub_v1_dev`. |
| `skol_treatments_v3_dev` | 6,963 | 1.5 GB | Treatments database for `production_v3_hand`. Output of `bin/extract_treatments_to_couchdb.py --experiment production_v3_hand` against `skol_dev`, run through the new dispatcher (`skol_classifier/extraction/`). Only the `classifier_logistic_v3` component fires today — the `taxpub_treatment_extractor` fork is wired in code but never runs in the Spark partition path because `article.xml` is not loaded into the partition row (see [v3_buildout.md §Phase G.1](v3_buildout.md)). Lift expected once G.1 lands. |
| `skol_treatments_full_v3_dev` | 0 | _(empty)_ | Per-experiment `full` (json_annotated) database for `production_v3_hand`. Created lazily but empty until `bin/treatments_to_json.py` runs against `skol_treatments_v3_dev`. |
| **Legacy taxa (pre-rename; retained for rollback)** | | | |
| `skol_taxa_dev` | 25,420 | 160.1 MB | Pre-rename original of `skol_treatments_dev`. Kept until Step 3-prod completes (per `docs/taxon_to_treatment_plan.md`). |
| `skol_taxa_full_dev` | 12,302 | 55.0 MB | Pre-rename original of `skol_treatments_full_dev`. |
| `skol_taxa_taxpub_v1_dev` | 43,046 | 254.5 MB | Pre-rename original of `skol_treatments_taxpub_v1_dev`. |
| `skol_taxa_migration_dev` | 23,009 | 16.2 MB | Feb-2026 dedup mapping table: `old_id → new_id` produced by `fixes/migrate_taxa_ids.py` when taxa IDs moved from provenance-based to content-based hashes. Historical artefact; not a current data store. Excluded by the Step-3 `migrate_taxa_to_treatments.py` denylist. |
| **Experiment-specific annotations** | | | |
| `skol_exp_taxpub_v1_ann` | 18,794 | 1.3 GB | `.ann` (`article.pdf.ann`) plus ingest metadata for the `taxpub_v1*` experiment family. Referenced from `skol_experiments` as `databases.annotations`. |
| `skol_exp_hand_ann` | 105 | 2.8 MB | _One `article.txt.ann` per doc; 105 entries matches `skol_golden`'s size. **INVESTIGATE**: confirm this is the hand-annotated annotations DB for the `hand_annotated` experiment (the experiment's `databases.annotations` field is missing, so this guess can't be confirmed automatically)._ |
| `skol_exp_production_v3_hand_ann` | 17,297 | 651 MB | `article.txt.ann` for the `production_v3_hand` predict step. Sourced from `skol_dev` (plain docs only — `is_taxpub=True` docs are skipped by `predict_classifier.py` and routed through the future taxpub fork instead). Each doc carries the YEDDA-tagged prediction plus the ingest metadata needed to extract Treatments. |
| `skol_exp_production_v3_jats_ann` | 86 | _(small)_ | `article.txt.ann` for the `production_v3_jats` predict runs (currently sparse — full v3_jats sweep has not yet run). |
| `skol_exp_production_v3_full_ann` | 86 | _(small)_ | `article.txt.ann` for the `production_v3_full` predict runs (currently sparse — full v3_full sweep has not yet run). |
| **Experiment 6 (layered extraction)** | | | |
| `skol_exp_experiment6_00_00_documents` | 409 (dev, 2026-12-12: 327 docling, 58 olmocr, 23 jats, 1 error; not yet on production) | _(small)_ | Structure OCR results, one record per ingest document under the ingest `_id` (`bin/structure_ocr.py`, `ingestors/structure_store.py`; design in [plans/structure-ocr-runs.md](plans/structure-ocr-runs.md)). Fields: `ingest_db`, `pdf_digest` (CouchDB's digest of the ingest `article.pdf`, so a re-run skips an unchanged PDF without downloading it), `route` (`docling`, `olmocr`, `jats`, `empty`, `error`), the classification (`source_kind`, `pages`, `scanned_pages`, `min_ppi`), `recorded_at`, `error` and, once read, the document model's `provenance`. Attachments: `document.json` (the document model, `document-model/1`) and the engine's raw output (`docling.json` or `olmocr.json`), so a new reader version re-reads without OCR. The ingest database is only read; `article.txt` is untouched until E6-8. Stage `00_00`: structure OCR precedes annotation (`01_00`). |
| **Django app data** | | | |
| `skol_collections_dev` | 3,979 | 2.8 MB | User-created collections (specimens/observations) synced from the Django app. Each doc has `type: collection` plus the same `treatment`/`description`/`ingest` shape as taxa so unified search works. Written by `django/search/couchdb_sync.py`. |
| `skol_collections_history_dev` | 4,153 | 3.2 MB | Append-only change history for collections (`change_type`, `changed_at`, prior `name`/`nomenclature`/`description`/`owner`). |
| `skol_comments_dev` | 6 | 0.1 MB | Threaded comments on collections (`body`, `author`, `path`, `parent_path`, `edit_history`, soft-delete + hidden flags). |
| **Configuration** | | | |
| `skol_experiments` | 11 | 0.4 MB | Experiment configuration documents — wires together ingest/training/treatments/annotations DBs and Redis keys per experiment. See "Experiments" below. |

## Where span offsets point (read this before resolving a span)

Every `*_spans` entry on a `treatments_prose` document
(`description_spans`, `nomenclature_spans`, …) carries `start_char` /
`end_char` / `start_line` / `end_line`.  **Those offsets are measured
against the treatment's `attachment_name` — normally
`article.txt.ann`, the YEDDA-annotated file — inside the treatment's
`annotations_db`.**

| field on the treatment | value for production_v4 | holds |
|---|---|---|
| `annotations_db` | `skol_exp_production_v4_01_00_ann_combined` | **`article.txt.ann` — the file the offsets index** |
| `attachment_name` | `article.txt.ann` | |
| `ingest.db_name` | `skol_dev` | `article.txt`, `article.pdf`, `article.page-headers.json`, `article.spans.v4.json` — **not** the annotated file |

Two traps, both hit in practice:

* **`ingest.db_name` reads as authoritative and is not.**  It names
  the raw-input database.  Resolving offsets against its
  `article.txt` succeeds and returns *plausible prose from elsewhere
  in the document* — `article.txt.ann` runs about 3.7 % longer
  because of the `[@…#Tag*]` markup, and the excess accumulates — so
  the mistake is silent.  A false "86 % of spans are mislocated"
  finding was built on exactly this; see §16 of
  `docs/data_quality_production_v4_model.md`.
* **The unversioned sibling is nearly empty.**
  `skol_exp_production_v4_ann_combined` has 1,826 docs;
  `skol_exp_production_v4_01_00_ann_combined` has 20,928.  Checking
  the former and concluding the attachment is missing repeats the
  first trap.

**Do not assemble attachment URLs by hand.**  Use
[`span_resolver.resolve_span()`](../span_resolver.py), which reads
`annotations_db` + `attachment_name`, refuses to fall back to
`ingest.db_name`, and verifies the span's `head` fingerprint so a
wrong resolution raises instead of returning something believable.
`bin/verify_spans` samples the corpus and checks the same thing;
run it after any re-extraction.

## Experiments

`skol_experiments` is the canonical wiring diagram. Each experiment document
points at the databases and Redis keys that step scripts (under
`bin/manage_experiment.py runstep <name> <step>`) read and write.

| Experiment | ingest | training | treatments | treatments_full | annotations | embedding key |
|---|---|---|---|---|---|---|
| `production` | `skol_dev` | `skol_training` | `skol_treatments_dev` | `skol_treatments_full_dev` | `""` _(explicit empty — falls back to ingest)_ | `skol:embedding:v1.1` |
| `taxpub_v1` | `skol_dev` | `skol_training_taxpub_v1` | `skol_treatments_taxpub_v1_dev` | `skol_exp_taxpub_v1_treatments_full` | `skol_exp_taxpub_v1_ann` | `skol:embedding:taxpub_v1` |
| `taxpub_v1_int8` | `skol_dev` | `skol_training_taxpub_v1` | `skol_treatments_taxpub_v1_dev` | `skol_exp_taxpub_v1_int8_treatments_full` | `skol_exp_taxpub_v1_ann` | `skol:embedding:taxpub_v1_int8` |
| `taxpub_v1_onnx_int8` | `skol_dev` | `skol_training_taxpub_v1` | `skol_treatments_taxpub_v1_dev` | `skol_exp_taxpub_v1_onnx_int8_treatments_full` | `skol_exp_taxpub_v1_ann` | `skol:embedding:taxpub_v1_onnx` |
| `jats_v1` | `skol_dev` | `skol_golden_ann_jats` | `skol_exp_jats_v1_treatments` ⚠ | `skol_exp_jats_v1_treatments_full` ⚠ | _(not set)_ | `skol:embedding:jats_v1` |
| `hand_annotated` | `skol_golden` | `skol_training` | `skol_exp_hand_annotated_treatments` ⚠ | `skol_exp_hand_annotated_treatments_full` ⚠ | _(not set)_ | `skol:embedding:hand_annotated` |
| `production_v2` | `skol_dev` | `skol_training_v2` | `skol_treatments_dev` | `skol_treatments_full_dev` | `""` _(explicit empty — falls back to ingest)_ | `skol:embedding:v2` |
| `jats_v2` | `skol_dev` | `skol_training_taxpub_v1` | `skol_treatments_taxpub_v1_dev` | `skol_exp_taxpub_v1_treatments_full` | `skol_exp_taxpub_v1_ann` | `skol:embedding:jats_v2` |
| `production_v3_hand` | `skol_dev` | `skol_training_v2_no_golden` | `skol_treatments_v3_dev` | `skol_treatments_full_v3_dev` | `skol_exp_production_v3_hand_ann` | `skol:embedding:v3_hand` |
| `production_v3_jats` | `skol_dev` | `skol_training_taxpub_v2_no_golden` | `skol_treatments_dev` | `skol_treatments_full_dev` | `skol_exp_production_v3_jats_ann` | `skol:embedding:v3_jats` |
| `production_v3_full` | `skol_dev` | `skol_training_v3_combined_no_golden` | `skol_treatments_dev` | `skol_treatments_full_dev` | `skol_exp_production_v3_full_ann` | `skol:embedding:v3_full` |

### Golden-set wiring (`databases.golden` / `databases.golden_ann`)

Added by `fixes/backfill_experiment_golden_fields.py` (Step 1.A of
`docs/golden_v2_plan.md`). `golden` is the plaintext DB used by
`predict_classifier.py` on the golden set; `golden_ann` is the
answer-key `.ann` DB `evaluate_golden.py` scores against.

| Experiment | golden | golden_ann |
|---|---|---|
| `production` | `skol_golden` | `skol_golden_ann_hand` |
| `hand_annotated` | `skol_golden` | `skol_golden_ann_hand` |
| `jats_v1` | `skol_golden` | `skol_golden_ann_jats` |
| `taxpub_v1` | `skol_golden` | `skol_golden_ann_jats` |
| `taxpub_v1_int8` | `skol_golden` | `skol_golden_ann_jats` |
| `taxpub_v1_onnx_int8` | `skol_golden` | `skol_golden_ann_jats` |
| `production_v2` | `skol_golden_v2` | `skol_golden_ann_hand_v2` |
| `jats_v2` | `skol_golden_v2` | `skol_golden_ann_jats_v2` |
| `production_v3_hand` | `skol_golden_v2` | `skol_golden_ann_hand_v2` |
| `production_v3_jats` | `skol_golden_v2` | `skol_golden_ann_hand_v2` |
| `production_v3_full` | `skol_golden_v2` | `skol_golden_ann_hand_v2` |

The JATS-trained experiments score against the JATS silver standard
(`skol_golden_ann_jats`), matching their training distribution. The
prior hardcoded literal in `bin/manage_experiment.py` evaluated every
experiment against `skol_golden_ann_hand` — that latent mis-pairing
is fixed by reading per-experiment values from the doc.

⚠ — Names ending in `_treatments` / `_treatments_full` are post-rename
values that the Step-3 migration script wrote into `skol_experiments`.
**INVESTIGATE**: the local CouchDB does **not** yet hold matching databases
for these experiments (no `skol_exp_jats_v1_treatments`, no
`skol_exp_hand_annotated_treatments`, etc.). Those will only exist after
the experiments are re-run; until then those experiment configs are valid
on paper but cannot be executed end-to-end.

### Phase 1 feature-annotation wiring (`databases.features_candidate` / `databases.features_status`)

Added per `docs/schema_constrained_pipeline.md` §10.4 deliverable 4.5.
The bootstrap Claude annotator (`bin/llm_annotate_features`) writes
to two sibling DBs per experiment:

- **`features_candidate`** — one doc per `(treatment, feature_label,
  field-relative offset)` from the bootstrap annotator's output.
  Reviewed in brat, promoted to `skol_golden_features`.
  Naming-convention fallback when unset:
  `skol_exp_<experiment>_02_50_features_candidate`.
- **`features_status`** — one doc per processed treatment carrying
  run-level metadata: `status` (`success` / `partial` / `error`),
  `annotation_count`, `dropped_span_count`, the `dropped_spans`
  recovery queue (LLM-returned spans that couldn't be coordinate-
  recovered), `attempt_count`, `last_attempt_at`, `model`,
  `error_message`.  Naming-convention fallback when unset:
  `skol_exp_<experiment>_02_50_features_status`.  Schema lives in
  `treatments_to_structured/status.py`.
- **`features_hand`** — one doc per reviewer-accepted annotation
  after the bootstrap output has been reviewed in brat and ingested
  via `bin/brat_ingest`.  Same shape as the candidate annotation
  plus review fields: `reviewer`, `reviewed_at`, `reviewer_action`
  (`kept` or `added`).  Bootstrap-provenance fields (`model`,
  `created_at`) are preserved on `kept` annotations; `null` on
  reviewer-added annotations.  Same `_id` scheme as the candidate
  DB (`<treatment_id>:<feature_label>:<start>`), so the two DBs
  can be joined by `_id` to compare bootstrap-vs-reviewed.
  Deleted annotations (rejected by the reviewer) are simply absent
  from the hand DB.  Naming-convention fallback when unset:
  `skol_exp_<experiment>_02_55_features_hand`.
Every annotation DB above may carry **`display_label`**: the label as
it was written before `brat_render.brat_safe_type` replaced everything
outside `[A-Za-z0-9_-]` with an underscore for brat's storage regex.
`feature_label` stays the identity and the wire form; `display_label`
is the form fit to show a reader — `Schäffer's reaction` where the
identity says `Sch ffer s reaction`, `Conidium length/width ratio`
where it says `Conidium length width ratio`.  Captured at parse time by
`llm_annotate`, carried through review by `brat_ingest`, and
backfilled for older annotations from their own spans by
`fixes/backfill_display_labels.py`.  Absent when sanitizing changed
nothing, which is the overwhelming majority.

- **`features_canonical`** — one doc per *canonical* annotation,
  derived from `features_candidate` by `bin/build_canonical_labels`.
  Same `_id` scheme, so it joins to the raw DB.  Carries the
  top-level `feature_label`, an `attribute_path` into the ragged
  attribute tree (`['Ascomata', 'height']`), and the named dimensions
  taken out of the label string: `medium` (a list — `Colony on OA and
  PCA` is one observation on two media), `condition` (`in culture` /
  `in vitro` / `in vivo` / `on host`), and `presence` (`absent` when
  the span says the structure was not found).  Provenance:
  `raw_label`, `source_db`, and `transforms` naming which rules fired.
  **Derived, never mutating** — the candidate DB keeps every label as
  the annotator emitted it, so the two are diffable.  Naming-convention
  fallback when unset:
  `skol_exp_<experiment>_02_57_features_canonical`.  Rules and guards
  in `treatments_to_structured/canonical_annotation.py`.

The status DB is queryable: `partial` treatments are the offline-
recovery script's input, `error` treatments are the retry queue,
`success` is what's safe to skip on the next bootstrap run.  See
the discussion in `docs/data_quality_production_v4_model.md` and
the `llm_annotate_features --force` / `--skip-existing` flags for
the operator controls.

| Experiment | features_candidate | features_status | features_hand | features_canonical |
|---|---|---|---|---|
| `production_v4` | `skol_exp_production_v4_02_50_features_candidate` | _(naming-convention fallback)_ | _(naming-convention fallback)_ | `skol_exp_production_v4_02_57_features_canonical` |

### Treatment quality verdicts (`databases.treatment_quality`)

- **`treatment_quality`** — one doc per prose treatment, `_id` = the
  treatment's `_id`, written by `bin/assess_treatments` (pipeline step
  `assess_treatments`, right after `extract_treatments`).  Shape:
  `{clean, flags, usable_text, gn_evaluated, checks_version,
  checked_at}`.  `flags` is the detector suite's `predicted_issues`
  (`triage_signals` + `merge_metric`) split on `|`, values kept.
  `clean` = no flags AND usable text AND the gnfinder check ran; it
  means no *known* pathology, not perfect.  `checks_version` hashes
  the detector sources, so adding a detector makes old verdicts stale
  and the next run reassesses them.  Convention:
  `skol_exp_<experiment>_02_70_treatment_quality`; no dev default.
  `manage_experiment create` writes it and a bare `update` backfills
  it.

## Lineage graph

```
                 ┌──────────────────────────────┐
                 │  skol_dev (primary ingest)    │
                 └──┬─────────────┬─────────────┘
                    │ extract     │ seed
                    │ treatments  │ (one-way)
                    ▼             │
   skol_treatments_dev            │
   skol_treatments_full_dev       │
   skol_treatments_taxpub_v1_dev  │
                                  │
                          ┌───────┴────────┐
                          │ skol_training   │
                          │ skol_training_  │
                          │   taxpub_v1     │
                          └───────┬────────┘
                                  │ review (brat round-trip)
                                  ▼
                          skol_ann_reviewed
                                  │
                                  │ fix_missing_yedda
                                  ▼
                          skol_ann_fixed
                                  │
                                  │ merge_yedda + enrich_ann_merged
                                  ▼
                          skol_ann_merged
                                  │
                                  ├─ hand-annotation pass overwrites
                                  │  ───────────────────────────────►  skol_training_v2  (v2 training set, .ann-only)
                                  │
                                  │ llm_relabel
                                  ▼
                          skol_staging
                          skol_training_llm_stage

   skol_golden  ─┬─  skol_golden_ann_hand
                └─  skol_golden_ann_jats   (built by curate_golden_dataset)
```

## Open investigation items

These are databases or experiment slots where I could not determine the
intent from code, docs, or doc shape alone:

1. **`skol_exp_hand_ann`** — 105 docs, one `article.txt.ann` each. The
   `hand_annotated` experiment in `skol_experiments` has no
   `databases.annotations` field, so the link is inferred by name + size
   match with `skol_golden` (also 105). **TODO: confirm the linkage and
   add `databases.annotations: skol_exp_hand_ann` to the experiment doc.**

2. **`jats_v1` and `hand_annotated` experiment treatments DBs** — The
   experiment docs reference `skol_exp_jats_v1_treatments`,
   `skol_exp_jats_v1_treatments_full`, `skol_exp_hand_annotated_treatments`,
   `skol_exp_hand_annotated_treatments_full` but those databases don't
   exist locally. Are those experiments archived, or pending an
   `extract_treatments_to_couchdb` run that hasn't happened yet?

3. **Production-experiment annotations** — _Resolved 2026-05-19_:
   `production` now carries `databases.annotations: ""` (explicit empty,
   matching the `ANNOTATIONS_DB_NAME` default in `bin/env_config.py`),
   with a `notes` field marking it as a placeholder until a 'best'
   experiment's databases are promoted into the slot. The context viewer's
   fallback to `ingest_db` (`skol_dev`) is the intentional behaviour while
   no specific annotations DB is chosen.
