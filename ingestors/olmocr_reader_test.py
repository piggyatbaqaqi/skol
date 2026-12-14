"""Tests for ingestors/olmocr_reader.py (E6-1a-3).

The input is synthetic olmOCR results JSONL, in the shape olmOCR 0.4.27
writes (scans30 run 20261211T164144): one record per document, with
the pages' character ranges and languages under ``attributes``.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Block,
    BlockKind,
    Document,
    SourceKind,
)
from ingestors.document_reader import ReadContext  # noqa: E402
from ingestors.olmocr_reader import (  # noqa: E402
    READER_NAME,
    READER_VERSION,
    OlmocrReader,
    find_record,
    split_blocks,
)

# Strict: E6-1b store integration (docs/plans/jats-reader.md §4)
# is not implemented yet; remove once it is.
_XFAIL_STORE_INTEGRATION = pytest.mark.xfail(
    strict=True, reason='E6-1b store integration not yet implemented')


def _record(source: str, pages: Sequence[Tuple[str, Optional[str]]],
            version: str = '0.4.27') -> Dict[str, Any]:
    """A results record for ``source`` whose pages have these texts and
    languages."""
    text, spans, start = '', [], 0
    for number, (page_text, _language) in enumerate(pages, start=1):
        text += page_text
        spans.append([start, start + len(page_text), number])
        start += len(page_text)
    return {
        'id': f'id-{Path(source).stem}',
        'text': text,
        'source': 'olmocr',
        'metadata': {'Source-File': source, 'olmocr-version': version,
                     'pdf-total-pages': len(pages)},
        'attributes': {
            'pdf_page_numbers': spans,
            'primary_language': [language for _text, language in pages],
        },
    }


def _write(path: Path, records: List[Dict[str, Any]]) -> Path:
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    return path


PAGES: List[Tuple[str, Optional[str]]] = [
    ('# Taxonomy\n\n'
     '5. S. castaneum Burt, n. sp.\nType: in herb.\n\n'
     'Fructification resupinate, 2–3 \\(\\mu\\)m thick.\n\n', 'en'),
    ('<table>\n<tr><td>Species</td><td>Spores</td></tr>\n</table>\n\n'
     '![Diagram of two probasidia](page_2_1.png)\n\n'
     '- Lamellae free.\n- Stipe central.\n\n', 'en'),
    ("Remarques sur l'espèce.\n", 'fr'),
    ('', None),
]

CONTEXT = ReadContext(
    doc_id='doc-1', source_pdf=Path('/data/skol/pdfs/paper.pdf'),
    recorded_at='2026-12-11T00:00:00+00:00', min_ppi=160)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    # Recorded paths are where olmOCR ran, not where ingest finds them.
    return _write(tmp_path / 'output_0.jsonl', [
        _record('/runs/x/other.pdf', [('Other text.\n', 'en')]),
        _record('/runs/x/paper.pdf', PAGES),
    ])


@pytest.fixture
def read(results: Path) -> Document:
    return OlmocrReader().read(results, CONTEXT)


def _kinds(blocks: Sequence[Block]) -> List[Tuple[BlockKind, str]]:
    return [(b.kind, b.text) for b in blocks]


# ---------------------------------------------------------------------
# Splitting a page into blocks
# ---------------------------------------------------------------------

def test_paragraphs_split_at_blank_lines() -> None:
    blocks = split_blocks('One.\nStill one.\n\n\nTwo.\n', 1, 'en')
    assert _kinds(blocks) == [(BlockKind.PARAGRAPH, 'One.\nStill one.'),
                              (BlockKind.PARAGRAPH, 'Two.')]


def test_heading_levels() -> None:
    blocks = split_blocks('# Taxonomy\n\n### Key to species\n', 1, 'en')
    assert [(b.kind, b.text, b.level) for b in blocks] == [
        (BlockKind.HEADING, 'Taxonomy', 1),
        (BlockKind.HEADING, 'Key to species', 3)]


def test_html_table() -> None:
    table = '<table>\n<tr><td>a</td><td>b</td></tr>\n</table>'
    assert _kinds(split_blocks(table + '\n', 1, 'en')) == [
        (BlockKind.TABLE, table)]


def test_image_link_is_a_figure_with_its_alt_text() -> None:
    blocks = split_blocks('![Two probasidia](page_2_1.png)\n', 1, 'en')
    assert _kinds(blocks) == [(BlockKind.FIGURE, 'Two probasidia')]


def test_list_items_keep_numbers_and_drop_bullets() -> None:
    text = '1. First.\n2) Second.\n- Bullet.\n* Star.\n+ Plus.\n'
    assert _kinds(split_blocks(text, 1, 'en')) == [
        (BlockKind.LIST_ITEM, '1. First.'),
        (BlockKind.LIST_ITEM, '2) Second.'),
        (BlockKind.LIST_ITEM, 'Bullet.'),
        (BlockKind.LIST_ITEM, 'Star.'),
        (BlockKind.LIST_ITEM, 'Plus.'),
    ]


def test_unmarked_lines_continue_a_list_item() -> None:
    # olmOCR's numbered taxon entries (scans30, Annals of the Missouri
    # Botanical Garden 3): the number line, then the type citation.
    blocks = split_blocks('5. S. castaneum Burt, n. sp.\nType: in herb.\n',
                          1, 'en')
    assert _kinds(blocks) == [
        (BlockKind.LIST_ITEM, '5. S. castaneum Burt, n. sp.\nType: in herb.')]


def test_blocks_carry_page_and_language() -> None:
    blocks = split_blocks('One.\n\nTwo.\n', 7, 'fr')
    assert {b.source.pages for b in blocks} == {(7,)}
    assert {b.source.boxes for b in blocks} == {()}
    assert {b.language for b in blocks} == {'fr'}


def test_empty_page_has_no_blocks() -> None:
    assert split_blocks('', 4, None) == []
    assert split_blocks('\n\n  \n', 4, None) == []


# ---------------------------------------------------------------------
# Choosing the record
# ---------------------------------------------------------------------

def test_record_is_chosen_by_file_name(results: Path) -> None:
    record = find_record(results, Path('/elsewhere/paper.pdf'))
    assert record['metadata']['Source-File'] == '/runs/x/paper.pdf'


def test_missing_record_is_refused(results: Path) -> None:
    with pytest.raises(ValueError, match='absent.pdf'):
        find_record(results, Path('absent.pdf'))


@_XFAIL_STORE_INTEGRATION
def test_reading_needs_the_source_pdf(results: Path) -> None:
    # The record is found by the PDF's file name, so there must be one.
    context = dataclasses.replace(CONTEXT, source_pdf=None)
    with pytest.raises(ValueError, match='source_pdf'):
        OlmocrReader().read(results, context)


def test_ambiguous_file_name_is_refused(tmp_path: Path) -> None:
    results = _write(tmp_path / 'output_0.jsonl', [
        _record('/runs/a/paper.pdf', [('A.\n', 'en')]),
        _record('/runs/b/paper.pdf', [('B.\n', 'en')]),
    ])
    with pytest.raises(ValueError, match='paper.pdf'):
        find_record(results, Path('paper.pdf'))


# ---------------------------------------------------------------------
# Reading a document
# ---------------------------------------------------------------------

def test_blocks_in_order_across_pages(read: Document) -> None:
    assert [(b.kind, b.source.pages) for b in read.blocks] == [
        (BlockKind.HEADING, (1,)),
        (BlockKind.LIST_ITEM, (1,)),
        (BlockKind.PARAGRAPH, (1,)),
        (BlockKind.TABLE, (2,)),
        (BlockKind.FIGURE, (2,)),
        (BlockKind.LIST_ITEM, (2,)),
        (BlockKind.LIST_ITEM, (2,)),
        (BlockKind.PARAGRAPH, (3,)),
    ]


def test_text_is_kept_as_olmocr_wrote_it(read: Document) -> None:
    # Including olmOCR's LaTeX for symbols; normalising it is not the
    # reader's job.
    assert read.blocks[2].text == (
        'Fructification resupinate, 2–3 \\(\\mu\\)m thick.')


def test_section_paths(read: Document) -> None:
    assert read.blocks[0].section_path == ()
    assert {b.section_path for b in read.blocks[1:]} == {('Taxonomy',)}


def test_paragraph_across_a_page_break_stays_two_blocks(
        tmp_path: Path) -> None:
    results = _write(tmp_path / 'output_0.jsonl', [_record(
        '/runs/x/paper.pdf', [('The spores are\n', 'en'),
                              ('globose, smooth.\n', 'en')])])
    doc = OlmocrReader().read(results, CONTEXT)
    assert [(b.text, b.source.pages) for b in doc.blocks] == [
        ('The spores are', (1,)), ('globose, smooth.', (2,))]


def test_block_languages_are_their_pages(read: Document) -> None:
    assert [b.language for b in read.blocks] == ['en'] * 7 + ['fr']


def test_provenance(read: Document) -> None:
    prov = read.provenance
    assert prov.source_kind is SourceKind.SCAN
    assert (prov.engine, prov.engine_version) == ('olmocr', '0.4.27')
    assert (prov.reader, prov.reader_version) == (READER_NAME, READER_VERSION)
    assert prov.recorded_at == '2026-12-11T00:00:00+00:00'
    # Detected languages, first appearance first; a page with none adds
    # nothing.
    assert prov.languages == ('en', 'fr')
    assert prov.confidence is None
    assert prov.min_ppi == 160
    assert prov.text_layer_discarded is True
    assert read.doc_id == 'doc-1'


def test_result_survives_a_round_trip(read: Document) -> None:
    assert Document.from_dict(read.to_dict()) == read
