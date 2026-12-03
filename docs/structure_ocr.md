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

Use code with caution.
￼
[ Input PDF ]
|
+------------+------------+
| |
[ Born-Digital ] [ Scanned/Legacy ]
| |
(Run Docling Pipeline) (Strip bad text layer)
| |
| (Run olmOCR Pipeline)
| |
+------------+------------+
|
[ Structured Markdown Output ]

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
  detect it and encode it as **bold**, the English convention for that
  emphasis.  A detector has to rebuild word boundaries as well: OCR
  keeps the gap between letters but not the wider gap between words, so
  *Erysiphe heraclei* comes out as one run.  A name lexicon (gnparser,
  gnfinder) can split such runs; a plain dictionary will not know the
  Latin.

### Not yet recorded as work

No Trello cards yet for key extraction, the *Sperrsatz* detector, or
recovering italics; they wait until the bake-off picks a tool.
