#!/usr/bin/env python3
"""
Score one OCR tool's output against a TaxPub XML ground truth.

Part of the OCR bake-off (Trello JnXFTlbK, E6-1a-2).  The XML that
Pensoft publishes beside a PDF says where the section headings, italic
taxon names, paragraphs, tables and figure captions are; this module
measures how many of them a tool's output recovers:

* headings: found as a heading, or at the start of a block (run-in
  headings such as "Diagnosis." in a treatment);
* italics: italic runs, and the subset that holds a taxon name;
* reading order: body paragraphs found, and how many pairs of them come
  out in the XML's order;
* tables: table count, and table cells found inside output tables;
* figure captions: found in a block of their own, merged into a body
  paragraph, or missing;
* words: bag-of-words precision and recall against the body text.

Tool output is read as markdown (Docling, olmOCR) or plain text (today's
``article.txt``).  Usage::

    ocr_bakeoff_score.py --truth article.xml --output docling.md
    ocr_bakeoff_score.py --truth article.xml --output article.txt \\
        --format text
"""

import argparse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

TP_NS = 'http://www.plazi.org/taxpub'

# Characters of a paragraph's or caption's normalised start that
# identify it in the output text.
ANCHOR_CHARS = 40
# Shorter body paragraphs are too generic to locate reliably.
MIN_PARAGRAPH_CHARS = 60


@dataclass
class Heading:
    """A section title from the XML.

    ``kind`` is ``'sec'`` for an article section, ``'treatment-sec'``
    for a section inside a taxon treatment (often run-in in the PDF).
    """
    text: str
    kind: str


@dataclass
class Truth:
    """What the TaxPub XML says the article contains."""
    headings: List[Heading] = field(default_factory=list)
    italics: List[str] = field(default_factory=list)
    taxon_italics: List[str] = field(default_factory=list)
    paragraphs: List[str] = field(default_factory=list)
    tables: List[List[str]] = field(default_factory=list)
    captions: List[str] = field(default_factory=list)
    body_text: str = ''


@dataclass
class Block:
    """One block of tool output: ``'heading'``, ``'paragraph'`` or
    ``'table'``; ``text`` has the markup removed."""
    kind: str
    text: str


@dataclass
class Parsed:
    """A tool's output, reduced to what the scorer compares."""
    blocks: List[Block] = field(default_factory=list)
    italics: List[str] = field(default_factory=list)
    tables: List[List[str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        """All block texts, joined by blank lines."""
        return '\n\n'.join(block.text for block in self.blocks)


def normalize(text: str) -> str:
    """Comparison form: NFKC, line-break hyphens joined, lower case,
    whitespace collapsed, leading section numbers and surrounding
    punctuation stripped."""
    raise NotImplementedError


def load_taxpub_truth(xml: bytes) -> Truth:
    """Read the ground truth from a TaxPub (JATS) article's XML."""
    raise NotImplementedError


def parse_markdown(markdown: str) -> Parsed:
    """Parse markdown that may carry HTML (olmOCR emits ``<i>`` and
    ``<table>``) into blocks, italic runs and table cells."""
    raise NotImplementedError


def parse_plain_text(text: str) -> Parsed:
    """Plain text: blank-line-separated paragraphs, no markup."""
    raise NotImplementedError


def heading_scores(truth: Truth, parsed: Parsed) -> Dict[str, Dict[str, int]]:
    """Per heading kind: ``total``, ``as_heading`` (a heading block
    whose text is the title) and ``at_block_start`` (any block that
    starts with the title, headings included)."""
    raise NotImplementedError


def italic_scores(truth: Truth, parsed: Parsed) -> Dict[str, Dict[str, int]]:
    """``all`` and ``taxon``: distinct italic runs in the XML
    (``total``) and how many are italic in the output (``found``)."""
    raise NotImplementedError


def reading_order(truth: Truth, parsed: Parsed) -> Dict[str, Any]:
    """Locate each body paragraph by its anchor in the output text.

    Returns ``total``, ``found`` and ``pairwise_order``: the share of
    pairs of found paragraphs that appear in the XML's order (1.0 when
    fewer than two are found).
    """
    raise NotImplementedError


def table_scores(truth: Truth, parsed: Parsed) -> Dict[str, Any]:
    """``truth_tables``, ``output_tables``, ``cells_total`` (distinct
    non-empty cells per XML table, summed) and ``cells_found`` (those
    present among the output's table cells)."""
    raise NotImplementedError


def caption_scores(truth: Truth, parsed: Parsed) -> Dict[str, int]:
    """Each caption is ``separate`` (its block holds no body paragraph
    anchor), ``merged`` (it shares a block with one) or ``missing``;
    plus ``total``."""
    raise NotImplementedError


def word_scores(truth: Truth, parsed: Parsed) -> Dict[str, float]:
    """Bag-of-words ``precision`` and ``recall`` of the output text
    against the XML body text."""
    raise NotImplementedError


def score(truth: Truth, parsed: Parsed) -> Dict[str, Any]:
    """Every measure above, keyed by name."""
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    raise NotImplementedError


def main(argv: Optional[List[str]] = None) -> int:
    """Score ``--output`` against ``--truth`` and print JSON."""
    raise NotImplementedError


if __name__ == '__main__':
    raise SystemExit(main())
