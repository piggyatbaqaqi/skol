#!/usr/bin/env python3
"""
Draw the OCR bake-off's scan set for the hand check (Trello JnXFTlbK).

Operator decisions, 2026-12-06:

* **30 scans, 5 from each of six groups** (``GROUPS``): The Journal of
  Mycology (1885–1908), Persoonia vols 1–19 (Naturalis), Cryptogamie
  Mycologie before 1995 (French), Sydowia (German/Latin), Mycotaxon
  (mykoweb, Ingenta), and the old bulletins and monographs on mykoweb.
* **4 consecutive pages per scan**, starting at a seeded random page
  whose window holds text the v4 model labelled Nomenclature or
  Description (any window when the document has none).
* **At least 140 DPI**: every page of the window must be a page-sized
  image of at least 140 DPI; a candidate that fails is skipped, with
  its reason, and the next one in the seeded order is tried.

``skol_dev`` does not mark scans, so each candidate is checked: a page
counts as scanned when one image covers most of it.

Output under ``--out-dir``:

* ``pdfs/<stem>.pdf``: the 4-page excerpt, the page images untouched;
* ``baseline/<stem>.txt``: today's ``article.txt`` for those pages;
* ``pages/<stem>/page-NNN.png``: each page rendered for transcription,
  NNN the page number in the original PDF;
* ``manifest.json`` (``ocr_bakeoff_manifest``), each entry with
  ``group``, ``dpi`` and ``source_pages`` [first, last];
* ``scans.json``: the draw's settings, the chosen ids per group and
  every skipped candidate with its reason.

Usage::

    ocr_bakeoff_scans.py --out-dir /data/skol/ocr-bakeoff/scans30 \\
        --seed 20261206
"""

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# In draw order.
GROUPS: Tuple[str, ...] = ('jmycology', 'persoonia', 'cryptogamie',
                           'sydowia', 'mycotaxon', 'bulletins')
PER_GROUP = 5
WINDOW_PAGES = 4
MIN_DPI = 140.0
# An image covering at least this share of the page makes it a scan.
SCAN_COVERAGE = 0.75
RENDER_DPI = 200
ANN_DB = 'skol_exp_production_v4_01_00_ann_combined'
TAXONOMIC_LABELS = ('Nomenclature', 'Description')


@dataclass
class ScanCheck:
    """How many of the window's ``pages`` are page-sized images, and the
    lowest of their resolutions (None when no page is)."""
    pages: int
    image_pages: int
    dpi: Optional[float]

    @property
    def is_scan(self) -> bool:
        """Every page of the window is a scanned image."""
        raise NotImplementedError


def group_of(row: Dict[str, Any]) -> Optional[str]:
    """The group of a ``_find`` row (``_id``, ``meta``, ``journal``,
    ``year``, ``volume``), or None."""
    raise NotImplementedError


def candidates_by_group(rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Every group, with the sorted ids of its rows."""
    raise NotImplementedError


def draw_order(ids: List[str], seed: int, group: str) -> List[str]:
    """``ids`` shuffled by a generator seeded from ``seed`` and
    ``group``; the same for the same arguments."""
    raise NotImplementedError


def split_pages(article_txt: str) -> Dict[int, str]:
    """Text per PDF page, keyed by the ``--- PDF Page N ...`` markers;
    the marker lines themselves are left out."""
    raise NotImplementedError


def taxonomic_pages(ann: str) -> Dict[int, int]:
    """Characters labelled Nomenclature or Description per PDF page, in
    a YEDDA ``article.txt.ann``; pages without any are left out."""
    raise NotImplementedError


def choose_window(weights: Dict[int, int], n_pages: int, size: int,
                  rng: random.Random) -> int:
    """The first page of a ``size``-page window: chosen by ``rng`` among
    the windows holding a page with weight, or among all windows when
    none does.  ValueError when ``n_pages < size``."""
    raise NotImplementedError


def check_scan(pdf: bytes, first: int, size: int) -> ScanCheck:
    """``ScanCheck`` for pages ``first`` .. ``first + size - 1``
    (1-based) of ``pdf``."""
    raise NotImplementedError


def excerpt_pdf(pdf: bytes, first: int, size: int) -> bytes:
    """A PDF of pages ``first`` .. ``first + size - 1`` (1-based)."""
    raise NotImplementedError


def render_pages(pdf: bytes, out_dir: Path, first: int,
                 dpi: int = RENDER_DPI) -> List[Path]:
    """Each page of ``pdf`` as ``out_dir/page-NNN.png``, numbered from
    ``first``."""
    raise NotImplementedError


def select(couch: Any, db: str, ann_db: str,
           by_group: Dict[str, List[str]], out_dir: Path, seed: int,
           per_group: int = PER_GROUP, size: int = WINDOW_PAGES,
           min_dpi: float = MIN_DPI
           ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch, check and excerpt candidates in each group's draw order
    until ``per_group`` are taken; returns the manifest entries and the
    skipped candidates (``group``, ``doc_id``, ``reason``)."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None, couch: Any = None) -> int:
    """Draw the set and write it; 0 on success.  ``couch`` replaces the
    client built from the ingest settings, for tests."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
