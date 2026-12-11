"""
The OCR bake-off's document manifest (Trello JnXFTlbK).

A manifest is a JSON file listing the documents of one bake-off run::

    {"version": 1,
     "documents": [
       {"stem": "taxpub_mycokeys2018",
        "doc_id": "0074752fa96959858e440af01f771e78",
        "pdf": "pdfs/taxpub_mycokeys2018.pdf",
        "xml": "pdfs/taxpub_mycokeys2018.xml",
        "text": "baseline/taxpub_mycokeys2018.txt",
        "scan": false}]}

``pdf`` is required; ``xml`` (TaxPub ground truth), ``text`` (today's
``article.txt``, the baseline) and ``doc_id`` are optional, and ``scan``
defaults to false.  A scan drawn by ``ocr_bakeoff_scans.py`` also has
``group``, ``dpi`` (the lowest page resolution) and ``source_pages``
([first, last] page of the original PDF that the excerpt holds).
Any document may have ``languages``, a non-empty list of Tesseract
language codes (``["deu", "lat"]``) for OCRing it.
Relative paths are relative to the manifest's directory.  Standard
library only: the Docling and olmOCR conda envs
import it too.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VERSION = 1


@dataclass
class Entry:
    """One document of a manifest, paths resolved."""
    stem: str
    pdf: Path
    xml: Optional[Path] = None
    text: Optional[Path] = None
    scan: bool = False
    doc_id: Optional[str] = None
    group: Optional[str] = None
    dpi: Optional[float] = None
    source_pages: Optional[Tuple[int, int]] = None
    languages: Optional[Tuple[str, ...]] = None


def _pages(value: Optional[List[int]]) -> Optional[Tuple[int, int]]:
    """``[first, last]`` as a tuple."""
    return None if value is None else (int(value[0]), int(value[1]))


def _languages(value: Any, where: str) -> Optional[Tuple[str, ...]]:
    """``languages`` as a tuple; ValueError unless a non-empty list of
    strings."""
    if value is None:
        return None
    if (not isinstance(value, list) or not value
            or not all(isinstance(code, str) and code for code in value)):
        raise ValueError(f'{where}: languages must be a non-empty list of '
                         f'language codes, not {value!r}')
    return tuple(value)


def load_manifest(path: Path) -> List[Entry]:
    """Read a manifest.

    Raises ValueError for an unknown version, a document without
    ``stem`` or ``pdf``, a repeated stem, or malformed ``languages``.
    """
    path = Path(path)
    data: Dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    if data.get('version') != VERSION:
        raise ValueError(f'{path}: manifest version {data.get("version")!r}'
                         f', expected {VERSION}')
    base = path.parent

    def resolve(value: Optional[str]) -> Optional[Path]:
        return None if value is None else base / value

    entries: List[Entry] = []
    seen: set = set()
    for i, doc in enumerate(data.get('documents', [])):
        stem = doc.get('stem')
        if not stem or not doc.get('pdf'):
            raise ValueError(f'{path}: document {i} needs stem and pdf')
        if stem in seen:
            raise ValueError(f'{path}: stem {stem!r} repeated')
        seen.add(stem)
        pdf = resolve(doc['pdf'])
        assert pdf is not None
        entries.append(Entry(stem, pdf, resolve(doc.get('xml')),
                             resolve(doc.get('text')),
                             bool(doc.get('scan', False)),
                             doc.get('doc_id'), doc.get('group'),
                             doc.get('dpi'), _pages(doc.get('source_pages')),
                             _languages(doc.get('languages'),
                                        f'{path}: document {stem!r}')))
    return entries
