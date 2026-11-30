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
defaults to false.  Relative paths are relative to the manifest's
directory.  Standard library only: the Docling and olmOCR conda envs
import it too.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class Entry:
    """One document of a manifest, paths resolved."""
    stem: str
    pdf: Path
    xml: Optional[Path] = None
    text: Optional[Path] = None
    scan: bool = False
    doc_id: Optional[str] = None


def load_manifest(path: Path) -> List[Entry]:
    """Read a manifest.

    Raises ValueError for an unknown version, a document without
    ``stem`` or ``pdf``, or a repeated stem.
    """
    raise NotImplementedError
