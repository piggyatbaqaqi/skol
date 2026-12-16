# Open-Source Layout-Aware OCR Pipeline Strategy

## 1. Project Profile & Constraints
* **Domain:** Taxonomic literature, books, and journal volumes.
* **Input Characteristics:** Mixed corpus consisting of born-digital PDFs alongside legacy scanned/image-only PDFs containing lower-quality, auto-generated OCR layers (e.g., historical Tesseract outputs).
* **Structural Anomalies:** Complex multi-column grids, inline figures positioned around page breaks, dense morphological matrices, species lists, and multi-page taxonomic tables. 
* **Hardware Architecture:** Local **Nvidia RTX 5090 (Laptop GPU)** with **24GB VRAM**.
* **Licensing & Access Model:** Open ecosystem released under a **GPL-3.0 license**. The destination platform is permanently free-access, with future operational sustainability driven by community crowdfunding (e.g., Patreon).

---

## 2. Recommended Processing Strategy
To balance computation efficiency with typographical fidelity (specifically preserving italics for *Genus species* names), the corpus should be routed through a two-tiered, adaptive Python pipeline.

```text
                    [ Input PDF ]
                          |
             +------------+------------+
             |                         |
     [ Born-Digital ]          [ Scanned/Legacy ]
             |                         |
  (Run Docling Pipeline)     (Strip bad text layer)
             |                         |
             |                (Run olmOCR Pipeline)
             |                         |
             +------------+------------+
                          |
            [ Structured Markdown Output ]
```

### Track A: Born-Digital PDFs (Targeted Parsing)
* **Primary Engine:** **Docling (by IBM Research)**
* **License:** MIT (Permissive).
* **Execution Profile:** Low VRAM footprint (~4GB). Runs as a lightweight CPU/GPU hybrid engine.
* **Why it fits:** It extracts text natively without destroying crisp vector fonts. It possesses the most robust native cell-merging and bounding logic for dense table matrices spanning awkwardly across page boundaries. It isolates inline figures, saves them as individual images, and generates corresponding `![](image.png)` tags inline.

### Track B: Scanned/Legacy PDFs (Vision-Language OCR)
* **Primary Engine:** **olmOCR (by Allen Institute for AI)**
* **License:** Apache 2.0 (Permissive).
* **Execution Profile:** Medium VRAM footprint (~14–16GB), utilizing a highly optimized `Qwen2-VL-7B-Instruct` model core.
* **Why it fits:** Legacy OCR layers often corrupt italics, special characters, and scientific shorthand. This pipeline bypasses embedded OCR noise by rendering pages directly to images. The vision model views the entire graphical landscape at once, intuitively reconstructing reading orders across tight column shifts and cleanly spitting out Markdown tables and LaTeX math formatting.

---

## 3. Alternative Tool Evaluation

| Tool Framework | Licensing Profile | Strengths | Weaknesses / Considerations |
| :--- | :--- | :--- | :--- |
| **Docling** | MIT | Class-leading native table extraction and reconstruction. | Performance scales best when utilizing its native multi-threading features. |
| **olmOCR** | Apache 2.0 | Vision-first framework natively reading chaotic multi-column shifts. | Requires a modern VLM serving runtime (e.g., `vLLM` or `SGLang`). |
| **Marker** | GPL-3.0 | Exceptional at finding, isolating, and cleanly cropping visual plates/illustrations. | Can struggle with complex, dense scientific grid structures unless augmented with an LLM. |
| **MinerU** | AGPL-3.0 | High layout-retention capability and automated equation conversion. | Demands rigid environment configurations and heavy compute resource allocations. |

---

## 4. Hardware Optimization Strategies (RTX 5090 with 24GB VRAM)
* **vLLM Multi-Batching:** When routing legacy pages through the `olmOCR` vision engine, configure `vLLM` or `SGLang` to serve the 7B model. 24GB of VRAM allows enough headroom to process batches of **4 to 8 document pages concurrently**, maxing out CUDA compute throughput.
* **Pre-Filtering Classification:** Implement a preliminary step in Python (via a lightweight library like `pdfplumber` or `pypdf`) to inspect the document matrix. If the document contains native fonts, pass it to Docling. If it contains zero embedded text or an unindexed bitmap layer (Type 3 fonts), programmatically direct it to the image-rendering step for olmOCR.

---

## 5. Reference Implementation Framework

The following core pipeline logic uses `docling` to extract Markdown and physical assets simultaneously from structured documents:

```python
import os
from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions

def setup_converter(output_dir: Path) -> DocumentConverter:
    """Configures Docling to extract layouts, tables, and physical images."""
    pipeline_options = PdfPipelineOptions()
    
    # 1. Enable table structure extraction
    pipeline_options.do_table_structure = True
    
    # 2. Enable physical image/figure extraction to disk
    pipeline_options.images_scale = 2.0  # Extract high-res versions for biological plates
    pipeline_options.generate_pictures = True
    
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )
    return converter

def process_taxonomic_pdf(pdf_path: str, output_base_dir: str):
    pdf_path = Path(pdf_path)
    base_dir = Path(output_base_dir)
    
    # Isolate extraction output directories for this specific volume
    doc_output_dir = base_dir / pdf_path.stem
    images_output_dir = doc_output_dir / "images"
    images_output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Parsing document architecture for: {pdf_path.name}...")
    converter = setup_converter(doc_output_dir)
    
    # Run parsing engine
    result = converter.convert(pdf_path)
    
    # Export and write physical cropped figures/plates to disk
    for element, _ in result.document.iterate_items():
        if element.label == "Picture":
            img_filename = f"figure_{element.id}.png"
            img_path = images_output_dir / img_filename
            with open(img_path, "wb") as f:
                element.image.pil_image.save(f, format="PNG")
    
    # Export finalized structured Markdown document
    markdown_content = result.document.export_to_markdown()
    md_path = doc_output_dir / f"{pdf_path.stem}.md"
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)
        
    print(f"Extraction successful. Assets deposited to: {doc_output_dir}")

if __name__ == "__main__":
    sample_pdf = "path/to/taxonomic_journal_volume.pdf"
    output_directory = "./taxonomy_corpus_output"
    process_taxonomic_pdf(sample_pdf, output_directory)
```

---

## 6. Decisions

### Working format: the Docling document (2026-11-30)

The operator decided (Trello JnXFTlbK):

* **`<stem>.docling.json`, a Docling document saved as JSON, is the working format** for every tool in the pipeline.
  * Docling writes it directly.
  * The Granite Docling V2 script (`bin/ocr_bakeoff_granite.py`) builds it from the model's output.
  * Other tools' output can be loaded into it.
* **Granite's raw DocLang is kept alongside it, as `<stem>.doclang.xml`.** That's the record of what the model wrote, kept for audits and reruns. It's one `<doclang>` root element, with the pages separated by `<page_break/>`, and it reads back into the same document.
* **Code reads the Docling document through docling-core's API**, never by walking the JSON itself. The schema changes often, items point to each other inside the file, and Docling's own boxes are measured from the bottom-left of the page.

Why:

* Every tool can produce the Docling document, while only Granite produces DocLang.
* Each item has a type, and its page, box in PDF points and character range. The website needs those to place figures and highlight text.
* DocLang is the model's exact output, but its coordinates are on a coarse 512 × 512 grid per page. Its specification is still at version 0.9.

The cost: the JSON is bulky. The MycoKeys 2018 article's file is 703 KB, against 43 KB of markdown, and the figure images are now embedded in it as well.

Neither format has given us italics so far. Docling leaves its `formatting` field empty, and Granite produced no inline formatting tags on the MycoKeys article. olmOCR marks a few (§7).

### Granite Docling V2 dropped from the bake-off (2026-12-11)

The operator decided (Trello JnXFTlbK) to stop running Granite in the
bake-off:

* **It's slow.** Locally on round100 (batch `20261211T004252`) it ran at
  8.6 pages/min, against Docling's 106.5 and olmOCR's 43.7.
* **It failed outright once.** On `taxpub_mycokeys_2022_3e6ee92a` it
  stopped with "Invalid DocLang XML: unclosed CDATA section", in both
  smoke runs.
* **Its strength is tables,** and the Markdown it produces can't
  represent cells that span several rows or columns.  Whether a second
  tool reads table pages is a separate question (§9, E6-1a-2h5), and
  olmOCR is the lead candidate there.

Its code stays in `bin/` for now, so that question can still test it.

### olmOCR is the OCR tool for scans (2026-12-11)

The operator decided (Trello JnXFTlbK) that scanned PDFs are read with
olmOCR.  On the 30 scans (§10, §11) it leads on every text measure:
character error rate 0.014 against Docling's 0.177 as run and 0.096 with
experimental fixes, and Latin names read exactly 0.93 against 0.61–0.66.
Docling remains the candidate for born-digital PDFs (§8).

E6-1a-2h4 (Index Fungorum user words for Tesseract) is dropped: only
Docling's Tesseract could use it.

### Docling for born-digital PDFs; the table hybrid is dropped (2026-12-11)

The operator decided (Trello JnXFTlbK) that PDFs with a text layer are
read with Docling, and scans with olmOCR.  This is the routing §2
proposed, now backed by measurements.  On the 100 born-digital Pensoft
articles (§8) Docling is the only fast tool that marks section headings
as headings (0.97) and keeps captions separate (0.88, against olmOCR's
0.39).  It runs at 144 pages a minute against olmOCR's 60.  Docling's
text loss on scans (§11) comes from its Tesseract pass; on born-digital
pages the text comes from the PDF's text layer (word recall 0.98).

This closes E6-1a-2.  E6-1a-2h5 (Trello 7KxB4Fvy, hybrid OCR for tables)
is dropped: it was meant to rescue Docling's tables on scans, and scans
now go to olmOCR, which reads tables as HTML.  Its scorer gap remains:
`ocr_bakeoff_score.table_scores` counts cell text only, so it would not
notice a transposed table in Docling's born-digital output (table cells
found 0.83).

## 7. Smoke-test findings: olmOCR on scans (2026-12-03)

The operator reviewed olmOCR's markdown for the three scans in the smoke
set: batch `20261203T050432`, run on Modal (see
`docs/ocr_bakeoff_modal.md`), in
`/data/skol/ocr-bakeoff/smoke/runs/20261203T050432/olmocr/`.  The scans
are A. H. Smith 1941 (`scan_contrunivmichherb_v5_1941_c1d6f9ac`, 128
pages), Mycotaxon 6(3) (`scan_mycotaxon_v6_ca712777`, 114 pages) and
Sydowia 22(5–6) (`scan_sydowia_v22_2648489c`, 121 pages, much of it in
German).  No ground truth exists for scans, so these are a reader's
findings with counts from the files, not scores.

### What olmOCR does well

* **Text: excellent, including the German in Sydowia.**
* **Special characters come through consistently:** µ 53 / 25 / 90
  times and × 162 / 2 / 233 times (Smith / Mycotaxon / Sydowia).
* **Tables: very good**, as HTML `<table>`s (5 in Mycotaxon, 7 in
  Sydowia).
* **Figure captions read well, and the illustrations add no OCR
  noise** to the text.

### What it misses

* **Identification keys keep their layout but are not encoded.**  The
  couplets read correctly but are plain text; turning them into a
  structure needs key-extraction code of our own.
* **Figures: about a third to a half are extracted**, and figures laid
  out in a grid tend to come out as a single image (4 / 4 / 8 image
  references).
* **No headings are marked** (0 `#` lines in any of the three).
* **Italics are rare, and bold is absent.**  The operator saw none.
  A search found a few `*…*` spans, all Latin names: 39 in Smith and 45
  in Sydowia, against hundreds of lines with a binomial in them, and 0
  in Mycotaxon.  So olmOCR can mark italics, but does it too seldom to
  rely on.

### Typography that carries meaning

* **Italics can be semantic, not decoration.**  Mycotaxon 6(3)'s index
  (line 2195 of the markdown) says: "New taxa are in CAPITALS, and the
  pages where they are published are in italics."  Losing italics there
  loses which page holds the protologue.  Capitals survive OCR; italics
  have to come from the OCR tool or be recovered from the image.
* **German letterspacing (*Sperrsatz*) marks emphasis**: a word set as
  `T h i s`.  Sydowia has 67 runs of four or more spaced letters, for
  example `E r y s i p h e h e r a c l e i DC.` and
  `A s c o s p o r e n, 4—6/Kleist.:`.  The operator's choice is to
  detect it and encode it as *italics*, the modern academic convention
  for that emphasis (2026-12-06; the 2026-12-03 choice was bold, which
  suits text scanned for keywords, not read).  A detector has to rebuild word boundaries as well: OCR
  keeps the gap between letters but not the wider gap between words, so
  *Erysiphe heraclei* comes out as one run.  A name lexicon (gnparser,
  gnfinder) can split such runs; a plain dictionary will not know the
  Latin.

### Not yet recorded as work

No Trello cards yet for key extraction, the *Sperrsatz* detector, or
recovering italics; they wait until the bake-off picks a tool.

## 8. Round-100 scores: born-digital Pensoft articles (2026-12-04)

The first scored round of the bake-off (Trello JnXFTlbK, E6-1a-2).

**The set:** 100 born-digital articles drawn at random (seed `20261204`)
from 2128 `skol_dev` candidates with a TaxPub XML to score against:
92 MycoKeys, 7 IMA Fungus and 1 other, 2695 pages
(`/data/skol/ocr-bakeoff/round100/manifest.json`, `fetch.json`).  Every
article is a Pensoft one, so these numbers say nothing about scans or
other publishers (see §7 for scans).

**The runs, all on Modal L40S** (`docs/ocr_bakeoff_modal.md`):

* **Run A**, batch `runs/20261204T213120`: baseline (today's
  `article.txt`), Docling and olmOCR on all 100 documents.
* **Granite Docling V2** on the first 25 documents, in two batches:
  * `runs-granite-pilot/20261204T213056` (documents 1–5);
  * `runs-granite-6to25/20261204T221142` (documents 6–25, 579 pages,
    3 h 40 min).

**Method:** each tool's output is scored against the XML by
`bin/ocr_bakeoff_score.py`, and the documents are pooled by
`bin/ocr_bakeoff_summary.py`:

* counts are found ÷ total summed over the documents;
* paragraph-pair order and word precision/recall are means per document;
* "at block start" counts run-in headings such as "Diagnosis." that
  begin a paragraph.

### All four tools, on the 25 documents Granite ran

| Measure | baseline | docling | olmocr | granite |
|---|---|---|---|---|
| Section headings as headings | 0.00 | 0.94 | 0.00 | 0.96 |
| Section headings at block start | 0.00 | 0.98 | 0.89 | 0.99 |
| Treatment headings as headings | 0.00 | 0.01 | 0.00 | 0.01 |
| Treatment headings at block start | 0.00 | 1.00 | 1.00 | 1.00 |
| Italics found | 0.00 | 0.00 | 0.06 | 0.02 |
| Taxon italics found | 0.00 | 0.00 | 0.06 | 0.02 |
| Paragraphs found | 0.99 | 0.93 | 0.97 | 0.92 |
| Paragraph pairs in order (mean) | 0.94 | 0.94 | 0.94 | 0.94 |
| Table cells found | 0.00 | 0.82 | 0.81 | 0.83 |
| Captions separate | 0.38 | 0.92 | 0.51 | 0.90 |
| Captions merged | 0.56 | 0.00 | 0.38 | 0.00 |
| Captions missing | 0.06 | 0.08 | 0.10 | 0.10 |
| Word precision (mean) | 0.65 | 0.70 | 0.70 | 0.69 |
| Word recall (mean) | 0.98 | 0.98 | 0.97 | 0.97 |
| Pages/min (all documents run) | – | 143.8 | 59.5 | 2.8 |

### Baseline, Docling and olmOCR on all 100 documents

| Measure | baseline | docling | olmocr |
|---|---|---|---|
| Section headings as headings | 0.00 | 0.97 | 0.00 |
| Section headings at block start | 0.00 | 0.99 | 0.88 |
| Treatment headings as headings | 0.00 | 0.01 | 0.00 |
| Treatment headings at block start | 0.00 | 1.00 | 0.99 |
| Italics found | 0.00 | 0.00 | 0.04 |
| Taxon italics found | 0.00 | 0.00 | 0.04 |
| Paragraphs found | 0.99 | 0.90 | 0.97 |
| Paragraph pairs in order (mean) | 0.96 | 0.96 | 0.96 |
| Table cells found | 0.00 | 0.83 | 0.87 |
| Captions separate | 0.45 | 0.88 | 0.39 |
| Captions merged | 0.49 | 0.01 | 0.50 |
| Captions missing | 0.06 | 0.11 | 0.11 |
| Word precision (mean) | 0.62 | 0.67 | 0.67 |
| Word recall (mean) | 0.98 | 0.98 | 0.97 |
| Pages/min (all documents run) | – | 143.8 | 59.5 |

### Reading the numbers

* **Docling recovers the most structure.** It is the only fast tool
  that marks section headings as headings and keeps figure captions out
  of the body text.
* **olmOCR is close on tables and text.** It marks no headings, and it
  merges about half the captions into paragraphs.
* **Granite matches Docling within ±0.02 on every measure, at about a
  fiftieth of the speed.**  The GPU was busy in 64 of 13,169 samples, so
  the time is not going to GPU work.  The 6–25 run cost roughly $7–8 at
  an estimated L40S rate (unverified against the Modal bill).
* **No tool recovers italics:** 0–6 % of taxon italics.  Italics must
  come from somewhere else, for example the PDF's font information.
* **No tool marks treatment sections (Diagnosis, Etymology, …) as
  headings,** although every structured tool starts a block with them.
  A detector has to promote them.
* **Paragraph-pair order is the same for every tool, the plain text
  layer included** (0.956–0.959 over 100).  So the pairs out of order
  probably reflect where the XML and the printed page disagree, not the
  tools.  Not checked.
* **Word precision is low for every tool, about 0.65.**  The truth is
  the XML's `<body>` only: the title, abstract and references (`<front>`
  and `<back>`) and the running heads are printed in the PDF but not
  counted.  So this measures extra text more than OCR errors.

These are measurements, not a decision: choosing the tool is the
operator's (Trello JnXFTlbK).

## 9. Plan from here (2026-12-11)

The operator approved this order (Trello JnXFTlbK):

1. **Rerun the 30 scans locally with the operator's languages,** scored
   with `bin/ocr_bakeoff_handcheck.py`.  Three runs:
   * Docling with each document's main languages
     (`scans30/manifest.json`);
   * Docling with the minority languages added
     (`scans30/manifest-minority.json`; 11 of the 30 documents differ);
   * olmOCR.

   The languages were checked by hand by the operator (ocr-bakeoff
   commits 321b0e1, 7c3441e).
2. **E6-1a-2h4 (Trello v6omG0VW):** Tesseract `--user-words` built from
   Index Fungorum.  Do taxon names improve?
3. **Choose the main OCR tool,** record the decision in §6, and close
   E6-1a-2.  Remove the stray "Use code with caution." line from §2 at
   the same time.
4. **E6-1a-2h5 (Trello 7KxB4Fvy):** hybrid OCR for tables.  Pages where
   Docling finds a table, or where Tesseract's orientation check reports
   a rotation, go to a second tool.  It starts with a scorer that checks
   table structure: the current scorers only count cell text.

Tables come after the main choice because they're 5% of scan pages and
13% of born-digital ones, while taxon names and running text affect
every page.  The main choice also shapes the table design.

**Status (2026-12-11):** step 1 is done (§10, §11).  Step 2 was dropped
and step 3 is done (§6).  Step 4 is dropped (§6).

The small Trello card hcjiUpEw (the pytest network guard needs
django.test) can be done alongside step 3.

## 10. Scans rerun with the operator's languages (2026-12-11)

Step 1 of §9.  The 30 scans (120 pages), run locally and scored with
`bin/ocr_bakeoff_handcheck.py`; the reports are `handcheck.md` in each
batch directory under `/data/skol/ocr-bakeoff/scans30/runs/`.

* Batch `20261211T164144`: baseline, Docling with each document's main
  languages, and olmOCR.
* Batch `20261211T164720`: Docling with the minority languages added.
* Batch `20261208T203228`, rescored for comparison: Docling with
  `eng, lat, fra, deu` for every document.

Power: AC on, battery 99 % and not charging, Rapid Charge off, platform
profile `performance` (not `max-power` as in earlier runs).

All 30 documents, pooled:

| Measure | Baseline | Docling, 4 fixed | Docling, main | Docling, + minority | olmOCR |
|---|---|---|---|---|---|
| Character error rate | 0.113 | 0.173 | 0.177 | 0.175 | 0.014 |
| Word error rate | 0.203 | 0.276 | 0.283 | 0.278 | 0.038 |
| Lines dropped | 0.057 | 0.160 | 0.178 | 0.170 | 0.005 |
| Lines invented | 0.091 | 0.148 | 0.187 | 0.165 | 0.005 |
| Latin names read exactly | 0.750 | 0.660 | 0.606 | 0.618 | 0.927 |
| Special characters kept | 0.659 | 0.468 | 0.602 | 0.606 | 0.838 |
| Captions read | 0.805 | 0.341 | 0.293 | 0.317 | 0.976 |
| Pages/min | – | 15.4 | 45.6 | 35.1 | 40.7 |

What it shows:

* **The language list barely changes Docling's text.**  Character
  error rate stays at 0.173–0.177 whichever list it gets.  Shorter
  lists make it faster: 45.6 pages/min with the main languages against
  15.4 with four for every document.
* **Leaving out `lat` costs Latin names.**  Names read exactly fall from
  0.660 to 0.606.  In Sydowia, whose main languages are mostly `deu`
  alone, they fall from 0.650 to 0.427.
* **Docling is worse than the existing text layer** (0.177 against
  0.113), and its errors sit in two groups: Cryptogamie (0.47) and
  Mycotaxon (0.50), against 0.02–0.08 elsewhere.
* **The loss is in Docling's pipeline, not in Tesseract.**  On
  Mycotaxon v89 page 372 (`page-143.png`), plain `tesseract -l eng`
  reads the page almost perfectly.  Docling's output drops the start of
  lines and the bold run-in labels ("Material examined:",
  "Distribution:", "Remarks: St…" becomes "ropharia").  These PDFs carry
  an old, poor text layer, and the pages are small (234 × 386 pt).
  Cause not yet found.
* **olmOCR is far ahead on every text measure** at about the same speed
  as Docling with the main languages.  The references were transcribed
  by Claude from the page images, not from olmOCR's output; both are
  vision models, though, so shared habits (silently normalised
  spellings) would not show up as errors.

## 11. Why Docling loses text on scans (2026-12-11)

Diagnosis of the Cryptogamie and Mycotaxon losses in §10.  Scripts,
outputs and scores are in `/data/skol/ocr-bakeoff/experiments/
docling-textloss/` (ocr-bakeoff commit 7324286).  Docling 2.152.0 with
its tesserocr engine.  Three causes, each confirmed on the pages
themselves:

1. **Docling trusts Tesseract's orientation check at any
   confidence.**  It runs the check (OSD) on every page and rotates the
   page by whatever it reports.  On its own 216 DPI renders, the check
   wrongly says 180° for an upright Cryptogamie page (confidence 1.68)
   and an upright Mycotaxon page (0.30), so those pages are read upside
   down as garbage.  A truly rotated page (Persoonia Table II) scored
   10.95.
2. **Docling recognises each detected line with the page's
   segmentation mode.**  It finds text lines on the whole page, then
   reads each line box on its own with `psm` AUTO, which re-analyses a
   thin strip as a page.  Some lines come back empty (both lines starting
   with an italic *Stropharia* on Mycotaxon page 372), and others lose
   their bold run-in labels.  Reading each box as a single line
   (`psm` 7) recovers them.  Plain `tesseract` on the same render reads
   the page well.
3. **Undersized PDF pages are read as pictures.**  Some source PDFs
   place a ~160 DPI scan on a page sized as if it were 300 DPI: Mycotaxon
   pages are 234 × 386 pt (3.25 in wide; the printed page is about
   6 in).  Docling's layout model then labels whole text pages as
   pictures, and its Markdown export leaves out text inside a picture.
   Five Mycotaxon text pages were lost this way.  `bin/ocr_bakeoff_scans.py`
   copies source pages unchanged, so production ingest has the same
   geometry.

Fixes 1 and 2 were tested by wrapping `tesserocr.PyTessBaseAPI` in an
experiment script, not by changing Docling.  All 30 scans:

| Docling variant | Char. error rate | Lines dropped | Latin names exact | Captions read |
|---|---|---|---|---|
| As run (§10, main languages) | 0.177 | 0.178 | 0.606 | 0.293 |
| + line fix (2) | 0.170 | 0.166 | 0.606 | 0.293 |
| + orientation only if confidence ≥ 3 (1) | 0.110 | 0.123 | 0.614 | 0.805 |
| + OCR render scale 4.5 instead of 3 | 0.096 | 0.109 | 0.657 | 0.829 |
| olmOCR, for comparison | 0.014 | 0.005 | 0.927 | 0.976 |

The orientation fix carries most of the gain: Cryptogamie's character
error rate falls from 0.47 to 0.07.

Fix 3, on the three affected Mycotaxon documents (v84, v89, v96), with
each page enlarged 1.875× so the scan sits at 160 DPI, plus fixes 1
and 2:

| Variant | Char. error rate | Lines dropped | Latin names exact |
|---|---|---|---|
| As run | 0.657 | 0.715 | 0.093 |
| Fixes 1, 2 and scale 4.5 | 0.492 | 0.496 | 0.206 |
| Fixes 1 and 2, pages enlarged | 0.028 | 0.029 | 0.440 |
| olmOCR | 0.006 | 0.007 | 0.944 |

Not yet done: all three fixes together on all 30 scans.  The confidence
threshold of 3 is a guess from five pages.  The page enlargement needs a
rule for production (the real DPI isn't recorded in the PDF).  Even with
the fixes, Docling reads Latin names much worse than olmOCR.

Fixes 1 and 2 were offered to Docling as two independent branches in the
operator's fork (2026-12-11): `fix/tesseract-osd-min-confidence` (an
`orientation_min_confidence` option, default 2.0, for both Tesseract
engines) and `fix/tesserocr-single-line-recognition`.  The default had
to come down from 5.0: Docling's own two-line rotated test pages score
only 2.8–3.1.

## 12. Reading tool output into the document model (E6-1a-3, 2026-12-11)

The operator decided (Trello 6z7UrMPX) to keep two document formats in
separate roles:

* **The Docling document** (§6) is how each tool's run is stored.
* **The document model** (`ingestors/document_model.py`,
  `document-model/1`, E6-1a-1) is what the later layers read.  It
  carries what the Docling document has no place for: assertions with
  their origins, section paths and OCR provenance.

Two readers convert between them, `ingestors/docling_reader.py` for
born-digital PDFs and `ingestors/olmocr_reader.py` for scans.  Both meet
the `DocumentReader` protocol in `ingestors/document_reader.py`.  It is
a `typing.Protocol` rather than an abstract base class: the readers
share no code, mypy checks conformance, and a plugin registry can hold
anything that conforms.  A base class can be added later for shared
code without breaking that.

Decisions, all 2026-12-11:

1. **`docling-core` (MIT) is a SKOL dependency,** `>=2.108,<3`, so
   code reads Docling documents through its API.
2. **A source span may give pages only** (`SourceSpan.pages`), for
   olmOCR, which reports a block's page but no box.  Nothing was stored
   in `document-model/1` yet, so the field is added without a new tag.
3. **Docling labels map to block kinds:** title and section header to
   heading; text and paragraph to paragraph; list item; table; picture
   and chart to figure; caption.  Every other label, such as footnote,
   table of contents (`document_index`), code and formula, becomes a
   paragraph with a `layout` assertion whose value is the Docling label,
   from `ocr-layout`.  They all stay in the text's flow; the assertion
   lets later layers treat them differently.
4. **Running heads and page footers are kept** as paragraphs in reading
   order, with `layout = page_header` or `page_footer` assertions.  The
   layout filter (E6-2) drops them, after taking the printed page
   numbers from them: a treatment is cited by its printed page as well
   as its PDF page.
5. **Table text is HTML,** so cells spanning rows or columns survive.
   olmOCR already writes HTML tables.
6. **Boxes are in PDF points with the origin at the top left.**  Docling
   measures from the bottom left; its reader converts.
7. **Readers are told, rather than work out,** the document id, the
   source PDF, the time recorded, Docling's version, the configured
   languages and `min_ppi` (`ReadContext`).  Ingest (E6-1a-4) supplies
   them.  This also keeps resolution out of the readers until the
   undersized-page anomaly (Trello TXPkVsAg) is settled.
8. **olmOCR's text splits into blocks** at blank lines: a `#` line is a
   heading at its level, an HTML table a table, an image link a figure
   (its alt text), and `-`, `*`, `+` or `1.` lines list items, with
   unmarked lines continuing the item.  Each block gets its page and that
   page's language.  A paragraph crossing a page break stays two blocks.

Also settled while writing the tests:

* **olmOCR is read from its results JSONL, not its Markdown.**  The
  JSONL keeps each page's character range, each page's language and the
  olmOCR version; the Markdown keeps none of them.  One results file
  holds many documents, so the record is chosen by the source PDF's
  file name.
* **A list item keeps its number** ("5. S. castaneum Burt, n. sp."),
  and bullet characters are dropped.  Numbered taxon entries are cited
  by number.  Docling keeps the number in a separate `marker` field;
  its reader puts it back.
* On the 30 scans, olmOCR wrote no `#` headings, and wrote symbols such
  as µ as LaTeX (`\(\mu\)`).  The reader keeps the text as olmOCR wrote
  it.
