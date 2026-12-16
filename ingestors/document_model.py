"""The document model every Experiment 6 layer reads (E6-1a-1).

Experiment 6 plan §8.8 item 1, and §8.1 for provenance.  A document is
a sequence of blocks in reading order.  Each block has a kind, its
text, its section path (heading ancestry), where it came from in the
source, and zero or more **assertions**: a layer's output that the
source itself states, with the origin that stated it.

Readers (structural OCR, E6-1a-3; JATS, E6-1b) produce this model.
Markdown is one way to print it (:meth:`Document.to_markdown`), for
display and prompts; it is not the interchange format.  The
interchange format is :meth:`Document.to_dict`, plain JSON-compatible
data tagged with :data:`SCHEMA`.

Every type validates itself on construction, so a block that can't be
what it claims is refused at once, whether it was built by a reader or
loaded back from storage.
"""
from __future__ import annotations

import dataclasses
import enum
import re
from typing import (
    Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple)

SCHEMA = 'document-model/2'
"""Tag written by :meth:`Document.to_dict`.  :meth:`Document.from_dict`
also reads :data:`SCHEMA_V1`, and refuses any other."""

SCHEMA_V1 = 'document-model/1'
"""The schema before inline spans: blocks load with no spans."""

TYPOGRAPHY_LABELS = ('italic', 'bold')
"""Span labels the markdown printer renders (as ``*…*`` and ``**…**``)."""


def _check_probability(name: str, value: Optional[float]) -> None:
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError(f'{name} must be in [0, 1], got {value!r}')


class BlockKind(str, enum.Enum):
    """What a block is, typographically.  Not what it means: meaning is
    an assertion or a layer's output."""

    HEADING = 'heading'
    PARAGRAPH = 'paragraph'
    LIST_ITEM = 'list_item'
    TABLE = 'table'
    FIGURE = 'figure'
    CAPTION = 'caption'
    KEY_COUPLET = 'key_couplet'


class SourceKind(str, enum.Enum):
    """How the source document reached us."""

    BORN_DIGITAL = 'born_digital'   # PDF with a real text layer
    SCAN = 'scan'                   # page images, OCRed
    JATS = 'jats'                   # publisher XML
    GG_XML = 'gg_xml'               # Plazi's GoldenGATE XML (GG-2)


@dataclasses.dataclass(frozen=True)
class Box:
    """A rectangle on one page, in the reader's page coordinates.
    Pages are numbered from 1."""

    page: int
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.page < 1:
            raise ValueError(f'page is numbered from 1, got {self.page}')
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError(f'inverted box {self!r}')


@dataclasses.dataclass(frozen=True)
class SourceSpan:
    """Where a block came from.  At least one of: page boxes (OCR; a
    block may cross a page), a 1-based inclusive line range (plain
    text), an element id or path (JATS), or 1-based pages alone, in
    ascending order (OCR that gives no boxes, such as olmOCR).

    ``printed_pages`` are the page numbers printed in the journal, as
    strings (``xii``, ``S12``), when the source states them (GG-2).
    They name pages, not a place in the source, so they never locate a
    block alone."""

    boxes: Tuple[Box, ...] = ()
    lines: Optional[Tuple[int, int]] = None
    element: Optional[str] = None
    pages: Tuple[int, ...] = ()
    printed_pages: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (not self.boxes and self.lines is None and not self.element
                and not self.pages):
            raise ValueError(
                'a source span needs boxes, lines, an element or pages')
        if self.pages and (
                self.pages[0] < 1
                or any(a >= b for a, b in zip(self.pages, self.pages[1:]))):
            raise ValueError(
                f'pages must be 1-based, ascending and distinct, '
                f'got {self.pages!r}')
        for printed in self.printed_pages:
            if not isinstance(printed, str) or not printed.strip():
                raise ValueError(
                    f'a printed page must be a non-empty string, '
                    f'got {printed!r}')
        if self.lines is not None:
            first, last = self.lines
            if first < 1 or first > last:
                raise ValueError(
                    f'line range must be 1-based and ordered, '
                    f'got {self.lines!r}')


@dataclasses.dataclass(frozen=True)
class Assertion:
    """A layer's output that the source states.

    ``layer`` names the layer it answers for (``layout``, ``article``,
    ``treatment``, ``block-label``, …), ``value`` the answer, and
    ``origin`` who stated it (``taxpub``, ``jats-sec-type``,
    ``ocr-layout``, ``hand-v2``, …).  A label value names the label set
    it belongs to, as models do (plan §8.5).
    """

    layer: str
    value: str
    origin: str
    label_set: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class InlineSpan:
    """Part of a block's text that the source marks up (E6-1b-1,
    docs/plans/jats-reader.md §3).

    ``start`` and ``end`` index the block's ``text``, end exclusive.
    ``label`` says what the range is: an entity label shared with the
    span layer (``TaxonName``, ``DOI``, ``Institution-code``,
    ``GenBank``, …) or typography (``italic``, ``bold``).  ``origin``
    says who stated it (``taxpub``, ``jats``, …).  ``metadata`` holds
    string pairs in key order, such as a name part's rank or a link's
    target; pairs rather than a dict keep the span hashable.

    Spans on one block may nest and overlap: each is an independent
    statement.
    """

    start: int
    end: int
    label: str
    origin: str
    metadata: Tuple[Tuple[str, str], ...] = ()

    def label_in(self, span_label_set: 'SpanLabeller') -> Optional[str]:
        """This span's label in ``span_label_set``'s vocabulary, or
        None when the set doesn't map it.  ``label`` stays the source's
        own (E6-1b-3)."""
        return span_label_set.label_for(self)

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(
                f'a span needs 0 <= start < end, got [{self.start}:{self.end}]')
        pairs = tuple(self.metadata)
        for pair in pairs:
            if (len(pair) != 2 or not isinstance(pair[0], str)
                    or not isinstance(pair[1], str)):
                raise ValueError(
                    f'span metadata must be string pairs, got {pair!r}')
        keys = [key for key, _value in pairs]
        if len(set(keys)) != len(keys):
            raise ValueError(f'duplicate span metadata key in {pairs!r}')
        object.__setattr__(self, 'metadata', tuple(sorted(pairs)))


class SpanLabeller(Protocol):
    """What :meth:`InlineSpan.label_in` needs of a span label set
    (``skol_classifier.span_label_set.SpanLabelSet``)."""

    def label_for(self, span: 'InlineSpan') -> Optional[str]:
        ...


@dataclasses.dataclass(frozen=True)
class Block:
    """One block in reading order.  ``level`` is required for a
    heading (1 = top) and forbidden otherwise.  ``confidence`` is the
    engine's, in [0, 1], when it gives one."""

    kind: BlockKind
    text: str
    source: SourceSpan
    section_path: Tuple[str, ...] = ()
    level: Optional[int] = None
    assertions: Tuple[Assertion, ...] = ()
    confidence: Optional[float] = None
    language: Optional[str] = None
    spans: Tuple[InlineSpan, ...] = ()

    def __post_init__(self) -> None:
        for span in self.spans:
            if span.end > len(self.text):
                raise ValueError(
                    f'span [{span.start}:{span.end}] runs past the block\'s '
                    f'{len(self.text)} characters')
        # One order whatever the reader's: by start, then longer first
        # (outer before inner).  The sort is stable for exact ties.
        object.__setattr__(self, 'spans', tuple(
            sorted(self.spans, key=lambda s: (s.start, -s.end))))
        if self.kind is BlockKind.HEADING:
            if self.level is None or self.level < 1:
                raise ValueError(
                    f'a heading needs a level of 1 or more, got {self.level!r}')
        elif self.level is not None:
            raise ValueError(f'only a heading has a level, not a {self.kind.value}')
        _check_probability('block confidence', self.confidence)


@dataclasses.dataclass(frozen=True)
class Provenance:
    """How a document's text was produced (plan §8.1, §8.12).

    ``engine`` and ``reader`` with versions; ``languages`` detected;
    mean engine ``confidence`` in [0, 1] when given; ``min_ppi`` of the
    page images for a scan; ``text_layer_discarded`` when an existing
    text layer was thrown away in favour of fresh OCR.
    """

    source_kind: SourceKind
    engine: str
    engine_version: str
    reader: str
    reader_version: str
    recorded_at: str
    languages: Tuple[str, ...] = ()
    confidence: Optional[float] = None
    min_ppi: Optional[int] = None
    text_layer_discarded: bool = False

    def __post_init__(self) -> None:
        _check_probability('provenance confidence', self.confidence)
        if self.min_ppi is not None and self.min_ppi <= 0:
            raise ValueError(f'min_ppi must be positive, got {self.min_ppi}')


@dataclasses.dataclass(frozen=True)
class Document:
    """A source document as blocks in reading order."""

    doc_id: str
    blocks: Tuple[Block, ...]
    provenance: Provenance

    def assertions_for(self, layer: str) -> List[Tuple[int, Assertion]]:
        """(block index, assertion) for every assertion on ``layer``,
        in reading order."""
        return [(i, a) for i, block in enumerate(self.blocks)
                for a in block.assertions if a.layer == layer]

    def spans_for(self, label: str) -> List[Tuple[int, InlineSpan]]:
        """(block index, span) for every span with ``label``, in
        reading order."""
        return [(i, s) for i, block in enumerate(self.blocks)
                for s in block.spans if s.label == label]

    def to_dict(self) -> Dict[str, Any]:
        """JSON-compatible form, tagged with :data:`SCHEMA`."""
        prov = dataclasses.asdict(self.provenance)
        prov['source_kind'] = self.provenance.source_kind.value
        prov['languages'] = list(self.provenance.languages)
        return {
            'schema': SCHEMA,
            'doc_id': self.doc_id,
            'provenance': prov,
            'blocks': [_block_to_dict(b) for b in self.blocks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Document':
        """Inverse of :meth:`to_dict`.  ``ValueError`` on another
        schema tag or an unknown block or source kind.  A
        :data:`SCHEMA_V1` document loads with no spans."""
        schema = data.get('schema')
        if schema not in (SCHEMA, SCHEMA_V1):
            raise ValueError(
                f'expected schema {SCHEMA!r}, got {schema!r}')
        prov = dict(data['provenance'])
        prov['source_kind'] = SourceKind(prov['source_kind'])
        prov['languages'] = tuple(prov.get('languages', ()))
        return cls(
            doc_id=data['doc_id'],
            blocks=tuple(_block_from_dict(b) for b in data['blocks']),
            provenance=Provenance(**prov),
        )

    def to_markdown(self) -> str:
        """Print for display and prompts.  Lossy by design: source
        spans, assertions, confidence and provenance are not printed,
        and of the inline spans only italic and bold are."""
        return '\n\n'.join(_block_to_markdown(b) for b in self.blocks)


def assign_section_paths(blocks: Sequence[Block]) -> Tuple[Block, ...]:
    """Fill each block's ``section_path`` from the headings before it.

    A block's path is the text of its enclosing headings, outermost
    first.  A heading's own path excludes itself.  A heading at level
    n closes every open heading at level n or deeper; skipped levels
    are allowed.
    """
    open_headings: List[Tuple[int, str]] = []
    result: List[Block] = []
    for block in blocks:
        if block.kind is BlockKind.HEADING:
            assert block.level is not None   # Block.__post_init__ checked
            while open_headings and open_headings[-1][0] >= block.level:
                open_headings.pop()
        path = tuple(text for _level, text in open_headings)
        result.append(dataclasses.replace(block, section_path=path))
        if block.kind is BlockKind.HEADING:
            assert block.level is not None
            open_headings.append((block.level, block.text))
    return tuple(result)


def _block_to_dict(block: Block) -> Dict[str, Any]:
    src = block.source
    return {
        'kind': block.kind.value,
        'text': block.text,
        'source': {
            'boxes': [dataclasses.asdict(b) for b in src.boxes],
            'lines': list(src.lines) if src.lines is not None else None,
            'element': src.element,
            'pages': list(src.pages),
            'printed_pages': list(src.printed_pages),
        },
        'section_path': list(block.section_path),
        'level': block.level,
        'assertions': [dataclasses.asdict(a) for a in block.assertions],
        'confidence': block.confidence,
        'language': block.language,
        'spans': [{'start': sp.start, 'end': sp.end, 'label': sp.label,
                   'origin': sp.origin, 'metadata': dict(sp.metadata)}
                  for sp in block.spans],
    }


def _block_from_dict(data: Mapping[str, Any]) -> Block:
    src = data['source']
    lines = src.get('lines')
    return Block(
        kind=BlockKind(data['kind']),
        text=data['text'],
        source=SourceSpan(
            boxes=tuple(Box(**b) for b in src.get('boxes', ())),
            lines=(int(lines[0]), int(lines[1])) if lines is not None
            else None,
            element=src.get('element'),
            pages=tuple(int(p) for p in src.get('pages', ())),
            printed_pages=tuple(str(p) for p in src.get('printed_pages', ())),
        ),
        section_path=tuple(data.get('section_path', ())),
        level=data.get('level'),
        assertions=tuple(Assertion(**a) for a in data.get('assertions', ())),
        confidence=data.get('confidence'),
        language=data.get('language'),
        spans=tuple(
            InlineSpan(start=int(sp['start']), end=int(sp['end']),
                       label=sp['label'], origin=sp['origin'],
                       metadata=tuple(sp.get('metadata', {}).items()))
            for sp in data.get('spans', ())),
    )


# A line that Markdown would read as a heading, list item or blockquote.
_BLOCK_MARKER = re.compile(r'^(\s*)(#|[-*+](?=\s)|>|\d+(?=[.)]\s))')


def _escape_line(line: str) -> str:
    match = _BLOCK_MARKER.match(line)
    if match is None:
        return line
    indent, marker = match.group(1), match.group(2)
    rest = line[match.end():]
    if marker[0].isdigit():         # '2. x' -> '2\. x'
        return f'{indent}{marker}\\{rest}'
    return f'{indent}\\{marker}{rest}'


def _escape(text: str) -> str:
    return '\n'.join(_escape_line(line) for line in text.split('\n'))


def _typography(block: Block) -> List[InlineSpan]:
    """The block's italic and bold spans that markdown can print: one
    that crosses an earlier one (overlaps without nesting) is dropped."""
    kept: List[InlineSpan] = []
    for span in block.spans:
        if span.label not in TYPOGRAPHY_LABELS:
            continue
        if any(k.start < span.start < k.end < span.end for k in kept):
            continue
        kept.append(span)
    return kept


def _with_emphasis(block: Block) -> str:
    """The block's text with its typography marked as markdown."""
    spans = _typography(block)
    if not spans:
        return block.text
    marker = {'italic': '*', 'bold': '**'}
    opens: Dict[int, List[int]] = {}
    closes: Dict[int, List[int]] = {}
    for i, span in enumerate(spans):
        opens.setdefault(span.start, []).append(i)
        closes.setdefault(span.end, []).append(i)
    out: List[str] = []
    for pos in range(len(block.text) + 1):
        # Close inner spans before outer ones, then open outer first.
        for i in sorted(closes.get(pos, ()), reverse=True):
            out.append(marker[spans[i].label])
        for i in opens.get(pos, ()):
            out.append(marker[spans[i].label])
        if pos < len(block.text):
            out.append(block.text[pos])
    return ''.join(out)


def _block_to_markdown(block: Block) -> str:
    kind = block.kind
    if kind is BlockKind.HEADING:
        assert block.level is not None
        return f"{'#' * block.level} {_with_emphasis(block)}"
    if kind is BlockKind.LIST_ITEM:
        return f'- {_with_emphasis(block)}'
    if kind is BlockKind.FIGURE:
        return f'![{block.text}]()'
    if kind is BlockKind.CAPTION:
        return f'*{block.text}*'
    if kind in (BlockKind.TABLE, BlockKind.KEY_COUPLET):
        return block.text
    return _escape(_with_emphasis(block))
