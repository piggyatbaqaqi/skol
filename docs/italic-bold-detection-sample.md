# Italic and bold detection: a sample to start from

Status: **reference only, not in use.** Trello E6-1c (UfZSZ4CK) proposes per-word italic and bold features for element recognition. The operator may skip that card entirely: at 13 cu, its benefit is unproven. This page keeps a starting point and its known problems, in case a later layer turns out to need typography.

## Where it came from

The operator supplied this code on 2026-11-30. Google Gemini generated it. It has not been run, tested or type-checked in this repository. It's kept verbatim below, so the critique refers to exactly this text.

## What it does

`analyze_word_style` takes a grayscale page image and one word box. It returns:
* `stroke_radius`: the 80th percentile of a distance transform over the word's ink, a proxy for stroke weight, so for bold;
* `slant_deg`: the shear angle that makes the columns of ink most peaked;
* `slant_confidence`: that peak's variance, divided by the variance with no shear.

`classify_line_words` calls it for every word on a line. It calls a word bold when the word's stroke radius is more than 1.25 times the line's median. It calls a word italic when the slant is between 7.5° and 21° and the confidence is above 1.15.

## Critique (Claude, 2026-11-30)

1. **Bold is measured against the same line.** A line set entirely in bold, such as a bold header or a run-in head like **Figure 1**, has a median equal to its own weight, so nothing on it reads as bold. Those are among the uses that motivate the feature. Measure against the body text of the page or document instead.
2. **Type size is mistaken for weight.** Stroke radius grows with type size, so a larger heading reads as bold. Divide by the x-height, or by the word box height, before comparing.
3. **Each word crop is thresholded on its own (Otsu).** On faint, uneven or bleed-through scans, a small crop gives an unstable threshold, and the stroke measure inherits the noise. Binarise once per page (for example Sauvola), then crop.
4. **Short words give little slant evidence.** *et*, *f.*, *sp.*, and initials like the *C.* in *C. foetens* have few vertical strokes, so the variance ratio is noisy, and the 1.15 cut-off will misfire on exactly the tokens of a binomial. Pass the confidence on rather than thresholding it.
5. **Slant is only part of italics.** Italic letterforms differ from roman: a single-storey *a*, a hooked *e*. Some italic faces barely lean, and roman capitals like A, V and W have diagonal strokes. A slant-only measure can't see this; a classifier trained on word images can.
6. **The page-skew sign convention needs checking.** `best_angle` subtracts `page_skew_deg`, while `zero_idx` looks for the angle *equal* to `page_skew_deg`. One of the two is probably the wrong sign.
7. **It throws away what a trainable feature needs.** `classify_line_words` returns yes/no flags. For element recognition, the continuous measurements (relative weight, slant, confidence) should go to the classifier, with thresholds used only for evaluation.
8. **It needs word boxes.** Tesseract and RapidOCR provide them, as does the PDF text layer. Granite gives only element boxes, and olmOCR gives no boxes at all.
9. **It doesn't meet house style:** 2-space indentation (PEP 8 wants 4), and no mypy run or `_test.py`. A test could use synthetic rendered words: roman, italic, bold, and slanted roman.

Born-digital PDFs don't need any of this: their font names and flags give italic and bold exactly (see E6-1c, and `docs/structure_ocr.md` §6). The image measurements are for scans only.

## The sample, verbatim

```python
import cv2
import numpy as np


def analyze_word_style(
    page_gray: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad: int = 4,
    page_skew_deg: float = 0.0,
) -> dict[str, float]:
  """
    Computes raw stroke-thickness (bold) and shear-variance (italic) metrics
    for a single word bounding box (x1, y1, x2, y2) on a grayscale page image.
    """
  h, w = page_gray.shape[:2]
  x1, y1, x2, y2 = bbox

  # Pad crop slightly to preserve Czech/French/German diacritics
  x1_p, y1_p = max(0, x1 - pad), max(0, y1 - pad)
  x2_p, y2_p = min(w, x2 + pad), min(h, y2 + pad)
  crop = page_gray[y1_p:y2_p, x1_p:x2_p]

  if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
    return {"stroke_radius": 0.0, "slant_deg": 0.0, "slant_confidence": 0.0}

  # Binarize: text = 255, background = 0
  _, binary = cv2.threshold(
      crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
  )

  # --- 1. BOLD METRIC: Distance Transform Stroke Radius ---
  # Measures half-width of strokes; 80th percentile ignores detached diacritics
  dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
  fg_radii = dist[binary > 0]
  stroke_radius = (
      float(np.percentile(fg_radii, 80)) if fg_radii.size > 0 else 0.0
  )

  # --- 2. ITALICS METRIC: Shear Sweep & Vertical Projection Variance ---
  # Sweep angles from -6 deg to +22 deg (positive = leans right, typical italics ~10-16 deg)
  angles = np.linspace(-6.0, 22.0, 29)
  ch, cw = binary.shape
  variances = []

  for angle in angles:
    shear = np.tan(np.deg2rad(angle))
    # Shift top of crop left to straighten right-leaning italic text
    x_offset = max(0.0, shear * ch)
    new_w = int(np.ceil(cw + abs(shear) * ch))

    M = np.array(
        [[1.0, -shear, x_offset if shear > 0 else 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    sheared = cv2.warpAffine(
        binary, M, (new_w, ch), flags=cv2.INTER_NEAREST, borderValue=0
    )

    # Vertical projection profile (sum of foreground pixels per column)
    col_sums = np.sum(sheared > 0, axis=0) / float(ch)
    variances.append(np.var(col_sums))

  variances = np.array(variances)
  best_idx = int(np.argmax(variances))
  best_angle = float(angles[best_idx]) - page_skew_deg

  # Ratio of peak variance to upright (0 deg) variance measures confidence
  zero_idx = int(np.argmin(np.abs(angles - page_skew_deg)))
  slant_confidence = float(variances[best_idx] / (variances[zero_idx] + 1e-6))

  return {
      "stroke_radius": stroke_radius,
      "slant_deg": best_angle,
      "slant_confidence": slant_confidence,
  }


def classify_line_words(
    page_gray: np.ndarray,
    line_bboxes: list[tuple[int, int, int, int]],
    page_skew_deg: float = 0.0,
) -> list[dict]:
  """
    Classifies all words in a single horizontal text line using relative stroke thickness.
    """
  metrics = [
      analyze_word_style(page_gray, b, page_skew_deg=page_skew_deg)
      for b in line_bboxes
  ]
  radii = [m["stroke_radius"] for m in metrics if m["stroke_radius"] > 0]
  median_radius = float(np.median(radii)) if radii else 1.0

  results = []
  for bbox, m in zip(line_bboxes, metrics):
    # Bold words typically have 25% to 45% thicker stroke radii than regular text on the same line
    rel_thickness = m["stroke_radius"] / median_radius
    is_bold = rel_thickness > 1.25

    # Italic text typically peaks between 8 deg and 20 deg with a clear variance jump
    is_italic = (7.5 <= m["slant_deg"] <= 21.0) and (
        m["slant_confidence"] > 1.15
    )

    results.append({
        "bbox": bbox,
        "is_bold": is_bold,
        "is_italic": is_italic,
        "rel_thickness": round(rel_thickness, 3),
        "slant_deg": round(m["slant_deg"], 1),
    })
  return results
```
