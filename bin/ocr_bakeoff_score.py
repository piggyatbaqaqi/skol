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
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set

from env_config import common_parser, get_env_config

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
    punctuation stripped.  Format characters (Unicode category Cf: soft
    hyphen, byte-order mark, zero-width space, word joiner) are dropped;
    NFKC keeps them, and TaxPub titles often begin with U+FEFF."""
    text = ''.join(c for c in unicodedata.normalize('NFKC', text)
                   if unicodedata.category(c) != 'Cf')
    text = _LINE_BREAK_HYPHEN.sub(r'\1\2', text)
    text = ' '.join(text.lower().split())
    text = _SECTION_NUMBER.sub('', text)
    return text.strip(' .:;,')


# "fun-\ngi" -> "fungi".
_LINE_BREAK_HYPHEN = re.compile(r'(\w)-[ \t]*\n\s*(\w)')
# "2. ", "2.1 ", "IV. " at the start of a title.
_SECTION_NUMBER = re.compile(r'^(?:\d+(?:\.\d+)*[.)]?|[ivxlc]+[.)])\s+')
# One italic run: <i>..</i>, <em>..</em>, *..* (not **), _.._ (not
# inside a word, so snake_case is not italic).
_ITALIC = re.compile(
    r'<(i|em)>(.*?)</\1>'
    r'|(?<![*\w])\*(?!\*)([^*\n]+?)(?<!\*)\*(?![*\w])'
    r'|(?<!\w)_(?!_)([^_\n]+?)_(?!\w)',
    re.S | re.I)
_TAG = re.compile(r'<[^>]+>')
_CELL = re.compile(r'<t[dh][^>]*>(.*?)</t[dh]>', re.S | re.I)
_HEADING = re.compile(r'^#{1,6}\s+(.*)$')
_COMMENT = re.compile(r'^\s*<!--.*-->\s*$')
_PIPE_SEPARATOR = re.compile(r'^:?-{2,}:?$')


def _local(tag: Any) -> str:
    """An element's tag without its namespace."""
    return tag.rsplit('}', 1)[-1] if isinstance(tag, str) else ''


def _text(element: ET.Element) -> str:
    """An element's text, whitespace collapsed."""
    return ' '.join(''.join(element.itertext()).split())


def _body_paragraphs(element: ET.Element) -> Iterator[ET.Element]:
    """Body ``<p>`` elements outside figures and tables, in order."""
    for child in element:
        name = _local(child.tag)
        if name in ('fig', 'table-wrap', 'caption'):
            continue
        if name == 'p':
            yield child
        else:
            yield from _body_paragraphs(child)


def _distinct(items: List[str]) -> List[str]:
    """``items`` without repeats, first occurrence kept."""
    return list(dict.fromkeys(items))


def load_taxpub_truth(xml: bytes) -> Truth:
    """Read the ground truth from a TaxPub (JATS) article's XML."""
    root = ET.fromstring(xml)
    body = root.find('body')
    truth = Truth()
    if body is None:
        return truth
    for element in body.iter():
        name = _local(element.tag)
        if name in ('sec', 'treatment-sec'):
            title = element.find('title')
            if title is not None and _text(title):
                truth.headings.append(Heading(_text(title), name))
    italics = [e for e in body.iter() if _local(e.tag) == 'italic']
    truth.italics = _distinct([_text(e) for e in italics if _text(e)])
    truth.taxon_italics = _distinct([
        _text(e) for e in italics
        if _text(e) and any(_local(d.tag) == 'taxon-name'
                            for d in e.iter())])
    truth.paragraphs = [_text(p) for p in _body_paragraphs(body)
                        if _text(p)]
    for element in body.iter():
        name = _local(element.tag)
        if name == 'table-wrap':
            cells = [_text(c) for c in element.iter()
                     if _local(c.tag) in ('td', 'th')]
            truth.tables.append([c for c in cells if c])
        elif name == 'fig':
            caption = element.find('caption')
            if caption is not None and _text(caption):
                truth.captions.append(_text(caption))
    truth.body_text = ' '.join(' '.join(body.itertext()).split())
    return truth


def _italic_text(match: 're.Match[str]') -> str:
    """The text inside one ``_ITALIC`` match."""
    return next(g for g in match.groups()[1:] if g is not None)


def _clean(text: str) -> str:
    """Markdown and HTML markup removed, entities decoded."""
    text = _ITALIC.sub(_italic_text, text)
    text = _TAG.sub('', text).replace('**', '')
    return html.unescape(text)


def _pipe_cells(line: str) -> List[str]:
    """The cells of one pipe-table row; [] for a separator row."""
    cells = [c.strip() for c in line.strip().strip('|').split('|')]
    if cells and all(_PIPE_SEPARATOR.match(c) for c in cells if c):
        return []
    return [' '.join(_clean(c).split()) for c in cells]


def parse_markdown(markdown: str) -> Parsed:
    """Parse markdown that may carry HTML (olmOCR emits ``<i>`` and
    ``<table>``) into blocks, italic runs and table cells."""
    parsed = Parsed()
    parsed.italics = [' '.join(_clean(_italic_text(m)).split())
                      for m in _ITALIC.finditer(markdown)]
    paragraph: List[str] = []

    def end_paragraph() -> None:
        if paragraph:
            parsed.blocks.append(
                Block('paragraph', _clean('\n'.join(paragraph))))
            paragraph.clear()

    def add_table(cells: List[str]) -> None:
        cells = [c for c in cells if c]
        parsed.tables.append(cells)
        parsed.blocks.append(Block('table', ' '.join(cells)))

    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if '<table' in stripped.lower():
            end_paragraph()
            chunk = [line]
            while '</table>' not in chunk[-1].lower() and i + 1 < len(lines):
                i += 1
                chunk.append(lines[i])
            add_table([' '.join(_clean(c).split())
                       for c in _CELL.findall('\n'.join(chunk))])
        elif stripped.startswith('|'):
            end_paragraph()
            cells: List[str] = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells.extend(_pipe_cells(lines[i]))
                i += 1
            add_table(cells)
            continue
        elif not stripped:
            end_paragraph()
        elif _COMMENT.match(stripped):
            pass
        elif _HEADING.match(stripped):
            end_paragraph()
            heading = _HEADING.match(stripped)
            assert heading is not None
            parsed.blocks.append(
                Block('heading', _clean(heading.group(1)).strip()))
        else:
            paragraph.append(stripped)
        i += 1
    end_paragraph()
    return parsed


def parse_plain_text(text: str) -> Parsed:
    """Plain text: blank-line-separated paragraphs, no markup."""
    return Parsed([Block('paragraph', chunk.strip())
                   for chunk in re.split(r'\n\s*\n', text)
                   if chunk.strip()])


def _starts_with(text: str, prefix: str) -> bool:
    """``text`` starts with ``prefix`` as a whole word or phrase."""
    return (text.startswith(prefix)
            and (len(text) == len(prefix)
                 or not text[len(prefix)].isalnum()))


def heading_scores(truth: Truth, parsed: Parsed) -> Dict[str, Dict[str, int]]:
    """Per heading kind: ``total``, ``as_heading`` (a heading block
    whose text is the title), ``at_block_start`` (any block that
    starts with the title, headings included) and ``at_line_start``
    (any line of any block that starts with it)."""
    blocks = [(b.kind, normalize(b.text)) for b in parsed.blocks]
    lines = [normalize(line) for b in parsed.blocks
             for line in b.text.splitlines()]
    result: Dict[str, Dict[str, int]] = {}
    for heading in truth.headings:
        title = normalize(heading.text)
        counts = result.setdefault(
            heading.kind, {'total': 0, 'as_heading': 0, 'at_block_start': 0,
                           'at_line_start': 0})
        counts['total'] += 1
        if any(kind == 'heading' and text == title for kind, text in blocks):
            counts['as_heading'] += 1
        if title and any(_starts_with(text, title) for _, text in blocks):
            counts['at_block_start'] += 1
        if title and any(_starts_with(line, title) for line in lines):
            counts['at_line_start'] += 1
    return result


def italic_scores(truth: Truth, parsed: Parsed) -> Dict[str, Dict[str, int]]:
    """``all`` and ``taxon``: distinct italic runs in the XML
    (``total``) and how many are italic in the output (``found``)."""
    found: Set[str] = {normalize(i) for i in parsed.italics}

    def counts(runs: List[str]) -> Dict[str, int]:
        wanted = {normalize(r) for r in runs} - {''}
        return {'total': len(wanted), 'found': len(wanted & found)}

    return {'all': counts(truth.italics),
            'taxon': counts(truth.taxon_italics)}


def _anchor(text: str) -> str:
    """The normalised start that locates ``text`` in the output."""
    return normalize(text)[:ANCHOR_CHARS].rstrip()


def _paragraph_anchors(truth: Truth) -> List[str]:
    """Anchors of the body paragraphs long enough to locate."""
    return [_anchor(p) for p in truth.paragraphs
            if len(normalize(p)) >= MIN_PARAGRAPH_CHARS]


def reading_order(truth: Truth, parsed: Parsed) -> Dict[str, Any]:
    """Locate each body paragraph by its anchor in the output text.

    Returns ``total``, ``found`` and ``pairwise_order``: the share of
    pairs of found paragraphs that appear in the XML's order (1.0 when
    fewer than two are found).
    """
    anchors = _paragraph_anchors(truth)
    text = normalize(parsed.text)
    positions = [p for p in (text.find(a) for a in anchors) if p >= 0]
    pairs = in_order = 0
    for i, first in enumerate(positions):
        for second in positions[i + 1:]:
            pairs += 1
            in_order += first < second
    return {'total': len(anchors), 'found': len(positions),
            'pairwise_order': in_order / pairs if pairs else 1.0}


def table_scores(truth: Truth, parsed: Parsed) -> Dict[str, Any]:
    """``truth_tables``, ``output_tables``, ``cells_total`` (distinct
    non-empty cells per XML table, summed) and ``cells_found`` (those
    present among the output's table cells)."""
    output_cells = {normalize(c) for table in parsed.tables for c in table}
    total = found = 0
    for table in truth.tables:
        cells = {normalize(c) for c in table} - {''}
        total += len(cells)
        found += len(cells & output_cells)
    return {'truth_tables': len(truth.tables),
            'output_tables': len(parsed.tables),
            'cells_total': total, 'cells_found': found}


def caption_scores(truth: Truth, parsed: Parsed) -> Dict[str, int]:
    """Each caption is ``separate`` (its block holds no body paragraph
    anchor), ``merged`` (it shares a block with one) or ``missing``;
    plus ``total``."""
    blocks = [normalize(b.text) for b in parsed.blocks]
    paragraph_anchors = _paragraph_anchors(truth)
    result = {'total': len(truth.captions), 'separate': 0, 'merged': 0,
              'missing': 0}
    for caption in truth.captions:
        anchor = _anchor(caption)
        holders = [b for b in blocks if anchor and anchor in b]
        if not holders:
            result['missing'] += 1
        elif any(not any(a in b for a in paragraph_anchors)
                 for b in holders):
            result['separate'] += 1
        else:
            result['merged'] += 1
    return result


def _words(text: str) -> 'Counter[str]':
    """Word counts of the normalised text."""
    return Counter(re.findall(r'\w+', normalize(text)))


def word_scores(truth: Truth, parsed: Parsed) -> Dict[str, float]:
    """Bag-of-words ``precision`` and ``recall`` of the output text
    against the XML body text."""
    wanted = _words(truth.body_text)
    got = _words(parsed.text)
    overlap = sum((wanted & got).values())
    got_total = sum(got.values())
    wanted_total = sum(wanted.values())
    return {'precision': overlap / got_total if got_total else 0.0,
            'recall': overlap / wanted_total if wanted_total else 0.0}


def score(truth: Truth, parsed: Parsed) -> Dict[str, Any]:
    """Every measure above, keyed by name."""
    return {'headings': heading_scores(truth, parsed),
            'italics': italic_scores(truth, parsed),
            'reading_order': reading_order(truth, parsed),
            'tables': table_scores(truth, parsed),
            'captions': caption_scores(truth, parsed),
            'words': word_scores(truth, parsed)}


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Score OCR output against a TaxPub XML ground truth '
                    '(Trello JnXFTlbK).')
    parser.add_argument('--truth', required=True, type=Path,
                        help='TaxPub XML (article.xml)')
    parser.add_argument('--output', required=True, type=Path,
                        help='the tool output to score')
    parser.add_argument('--format', choices=('markdown', 'text'),
                        default='markdown',
                        help='how to read --output (default: markdown)')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Score ``--output`` against ``--truth`` and print JSON."""
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    truth = load_taxpub_truth(args.truth.read_bytes())
    text = args.output.read_text(encoding='utf-8')
    parsed = (parse_markdown(text) if args.format == 'markdown'
              else parse_plain_text(text))
    print(json.dumps(score(truth, parsed), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
