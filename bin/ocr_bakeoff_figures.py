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

import hashlib
import json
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
    index: List[Dict[str, Any]] = []
    folder = f'{stem}.figures'
    for number, figure in enumerate(figures, start=1):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
        name = f'{folder}/fig{number:03d}.png'
        figure.image.save(out_dir / name, format='PNG')
        width, height = figure.image.size
        index.append({
            'file': name, 'page': figure.page,
            'bbox': None if figure.bbox is None else list(figure.bbox),
            'caption': figure.caption, 'width': width, 'height': height,
            'sha256': hashlib.sha256(
                (out_dir / name).read_bytes()).hexdigest()})
    (out_dir / f'{stem}.figures.json').write_text(
        json.dumps(index, indent=1), encoding='utf-8')
    return index


def docling_figures(document: Any) -> List[Figure]:
    """The pictures of a DoclingDocument converted with
    ``generate_picture_images``; pictures without an image are skipped."""
    figures: List[Figure] = []
    for picture in document.pictures:
        image = picture.get_image(document)
        if image is None:
            continue
        page, bbox = _page_and_bbox(document, picture)
        figures.append(Figure(image, page, bbox,
                              picture.caption_text(document)))
    return figures


def _page_and_bbox(document: Any,
                   item: Any) -> Tuple[int, Optional[BBox]]:
    """An item's first page and its box, top-left origin; (0, None)
    when it has no provenance."""
    if not item.prov:
        return 0, None
    prov = item.prov[0]
    height = document.pages[prov.page_no].size.height
    box = prov.bbox.to_top_left_origin(height)
    return prov.page_no, (box.l, box.t, box.r, box.b)


def crop_box(image: Any, bbox: BBox,
             page_size: Tuple[float, float]) -> Any:
    """Crop ``bbox`` (page units, top-left origin) out of ``image``, a
    render of a page of ``page_size`` (width, height); clamped to the
    image."""
    width, height = image.size
    sx, sy = width / page_size[0], height / page_size[1]
    left, top, right, bottom = bbox

    def clamp(value: float, limit: int) -> int:
        return max(0, min(limit, round(value)))

    return image.crop((clamp(left * sx, width), clamp(top * sy, height),
                       clamp(right * sx, width), clamp(bottom * sy, height)))


def figure_count(out_dir: Path, stem: str) -> Optional[int]:
    """How many figures ``<stem>.figures.json`` lists; None without one."""
    path = out_dir / f'{stem}.figures.json'
    if not path.is_file():
        return None
    return len(json.loads(path.read_text(encoding='utf-8')))
