#!/usr/bin/env python3
"""
Figure images for the OCR bake-off (Trello JnXFTlbK).

Tools that can crop figures (Docling, Granite Docling) hand them here as
``Figure`` objects; ``write_figures`` saves each as
``<stem>.figures/fig001.png`` … and writes the index
``<stem>.figures.json``: one entry per figure with its file, page,
bounding box (page points, top-left origin), caption, pixel size and
sha256.  A tool that ran but found no figures writes an empty index; a
tool that cannot extract figures (olmOCR, the baseline) writes none, so
``figure_count`` can tell "none found" from "not extracted".

Figures are not scored yet; they are kept for a later web-site feature
(licence permitting).  Pillow is the only dependency beyond the
standard library.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

BBox = Tuple[float, float, float, float]


@dataclass
class Figure:
    """One cropped figure: a PIL image and where it came from."""
    image: Any
    page: int
    bbox: Optional[BBox] = None
    caption: str = ''


def write_figures(stem: str, out_dir: Path,
                  figures: Iterable[Figure]) -> List[Dict[str, Any]]:
    """Save ``figures`` and their index under ``out_dir``; return the index."""
    raise NotImplementedError


def docling_figures(document: Any) -> List[Figure]:
    """The pictures of a DoclingDocument converted with
    ``generate_picture_images``; pictures without an image are skipped."""
    raise NotImplementedError


def crop_box(image: Any, bbox: BBox,
             page_size: Tuple[float, float]) -> Any:
    """Crop ``bbox`` (page units, top-left origin) out of ``image``, a
    render of a page of ``page_size`` (width, height); clamped to the
    image."""
    raise NotImplementedError


def figure_count(out_dir: Path, stem: str) -> Optional[int]:
    """How many figures ``<stem>.figures.json`` lists; None without one."""
    raise NotImplementedError
