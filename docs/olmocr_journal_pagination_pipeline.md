# Extracting Internal Journal Page Numbers Alongside olmOCR

Because `olmOCR` strips running headers and footers during transcription, the cleanest approach for scanned journal volumes is a **two-track pipeline**: run `olmOCR` for the body text and tables, and run a fast, targeted header/footer crop pass with **PyMuPDF** + **Tesseract** (or `olmOCR`'s own rendered page images) to map each `pdf_page_number` to its printed journal page number, then smooth the sequence across the volume.

## 1. Extract Raw Margin Candidates

Journal page numbers sit reliably in the top or bottom 8–10% of the page (either centered or alternating left/right for verso/recto pages). Instead of running OCR over the whole page twice, render just the header and footer strips at ~200 DPI and run Tesseract in single-line mode (`--psm 6` or `--psm 7`):

```python
import re
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

def extract_margin_candidates(pdf_path: str, margin_ratio: float = 0.09, dpi: int = 200) -> list[dict]:
    doc = fitz.open(pdf_path)
    results = []

    for page_idx, page in enumerate(doc, start=1):  # 1-indexed to match olmOCR pdf_page_number
        rect = page.rect
        top_clip = fitz.Rect(0, 0, rect.width, rect.height * margin_ratio)
        bot_clip = fitz.Rect(0, rect.height * (1 - margin_ratio), rect.width, rect.height)

        candidates = []
        for zone, clip in (("top", top_clip), ("bottom", bot_clip)):
            pix = page.get_pixmap(clip=clip, dpi=dpi, colorspace=fitz.csGRAY)
            img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
            raw_text = pytesseract.image_to_string(
                img, config="--psm 6 -c tessedit_char_whitelist=0123456789ivxlcdmIVXLCDM-– "
            ).strip()
            
            # Match standalone Arabic or Roman numerals (e.g., "261", "- 42 -", "xiv")
            nums = re.findall(r"\b(?:\d{1,4}|[ivxlcdm]{1,8})\b", raw_text, flags=re.IGNORECASE)
            if nums:
                candidates.append((zone, nums, raw_text))

        results.append({"pdf_page_number": page_idx, "candidates": candidates})
    return results
```

## 2. Reconcile & Interpolate Across the Volume

OCR on narrow margin strips occasionally misses a number (e.g., on title pages or full-page plates) or misreads a digit (`261` -> `281`). Because journal pagination is strictly monotonic (`page_n + 1`), you can get near-100% accuracy by fitting a simple offset consensus:

1. **Find the dominant offset:** For every Arabic numeral $p_{\text{printed}}$ detected on PDF page $i$, compute $\Delta = p_{\text{printed}} - i$. Take the mode of $\Delta$ across the article or issue (note: if the volume contains unnumbered full-page plates, compute $\Delta$ locally over a sliding window of ~5–10 pages).
2. **Fill gaps and fix misreads:** Where $\Delta$ is consistent, assign `printed_page = pdf_page_number + delta` even on first pages of articles where the header is suppressed, and flag plates (where $p_{\text{printed}}$ stays constant or jumps) for inspection.

## 3. Join Back to `olmOCR` Output for Citations

In `olmOCR`'s Dolma JSONL output, `attributes["pdf_page_number"]` gives the start and end character offsets in `text` for every `pdf_page_number`:

```python
import json

def map_spans_to_journal_pages(dolma_record: dict, page_lookup: dict[int, str]) -> list[dict]:
    """Attaches printed journal page numbers to olmOCR character spans."""
    mapped = []
    for start_char, end_char, pdf_page in dolma_record["attributes"]["pdf_page_number"]:
        mapped.append({
            "pdf_page": pdf_page,
            "journal_page": page_lookup.get(pdf_page),
            "start_char": start_char,
            "end_char": end_char,
        })
    return mapped
```

When extracting an artifact (e.g., a taxonomic treatment, figure caption, or table), look up its character offset in `mapped`—if an artifact spans two PDF pages, you immediately get the exact range (e.g., `pp. 261–262`).
