"""Tests for ingestors/gg_reader.py (GG-2, docs/plans/gg-xml-target.md
§3.1 and §4).

The reader turns one Plazi treatment's GG-XML into the document model
and keeps what Plazi said as Plazi said it (operator, 2026-12-16):

* **Blocks**: each ``paragraph``, ``heading``, ``caption`` and
  ``table``, in reading order.  A ``heading`` inside a ``paragraph``
  becomes a heading block; a ``table`` inside one becomes a table block
  after the paragraph's own text.  ``keyLead`` paragraphs become key
  couplets.  MODS metadata is not read.
* **Assertions**, origin ``plazi-curated`` when the document carries
  any ``IM.*_approvedBy`` mark, else ``plazi-pensoft``: the treatment
  (Plazi's treatment UUID, the document's ``docId``), then the
  innermost ``subSubSection`` type, verbatim.
* **Spans**: every inline element, labelled with its GG name verbatim
  and with all its attributes as metadata.  ``emphasis`` becomes
  ``italic`` and/or ``bold``.  A ``normalizedToken``'s text is its
  ``originalValue`` (the character as printed); Plazi's normalized form
  is kept as ``normalized``.  Mapping GG names to SKOL labels is the
  label set's job (GG-3a), not the reader's.
* **Source**: the GG ``id`` (else an XML path); 1-based physical pages
  from ``pageId``/``lastPageId``; boxes from ``blockId``/``lastBlockId``
  or ``box`` (a heading with neither takes its paragraph's
  ``blockId``); printed pages from ``pageNumber``/``lastPageNumber``.
  When every ``pageId`` in the document is 0, which is how Pensoft
  uploads mark pages they never resolved, all page information is
  unknown and left out.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Box,
    Document,
    SourceKind,
)
from ingestors.document_reader import (  # noqa: E402
    DocumentReader,
    ReadContext,
)
from ingestors.gg_reader import GgReader  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'plazi'
CURATED_FIXTURE = FIXTURES / '03E587A1FFB1E93AFCAF647B8FFD8B92.xml'
PENSOFT_FIXTURE = FIXTURES / '54496DA047999E86D24CD1B3B71B163D.xml'
PENSOFT_NO_PAGES_FIXTURE = FIXTURES / '2757D973FE1557F7B635D27D8BFFAA59.xml'
KEY_FIXTURE = FIXTURES / '9C19878F706EFFD4FF7617C4FAA4B5A3.xml'

MODS = 'http://www.loc.gov/mods/v3'

# A curated (GoldenGATE Imagine) treatment, modelled on Persoonia 54.07.
CURATED = f'''<?xml version="1.0" encoding="UTF-8"?>
<document docId="AAAA0000" docVersion="7" docLanguage="en"
 checkinUser="felipe" IM.treatments_approvedBy="felipe"
 IM.taxonomicNames_approvedBy="felipe">
<mods:mods xmlns:mods="{MODS}"><mods:titleInfo>
<mods:title>MODS title, not read</mods:title>
</mods:titleInfo></mods:mods>
<treatment id="T1" httpUri="http://treatment.plazi.org/id/AAAA0000"
 pageId="28" lastPageId="29" pageNumber="253" lastPageNumber="254">
<subSubSection id="S1" type="nomenclature" pageId="28" pageNumber="253">
<paragraph id="P1" blockId="28.[831,1474,686,742]" pageId="28"
 pageNumber="253"><heading id="H1" level="2" box="[831,1474,686,742]"
 pageId="28" pageNumber="253"><taxonomicName id="N1" box="[831,1100,686,710]"
 kingdom="Fungi" rank="species" genus="Cortinarius" species="subanomalus"
 authority="Xie" pageId="28" pageNumber="253"><emphasis id="E1"
 bold="true"
 italics="true">Cortinarius subanomalus</emphasis></taxonomicName> Xie, <taxonomicNameLabel
 id="L1"
 rank="species" pageId="28" pageNumber="253">sp. nov.</taxonomicNameLabel></heading></paragraph>
</subSubSection>
<subSubSection id="S2" type="description" pageId="28" lastPageId="29"
 pageNumber="253" lastPageNumber="254">
<paragraph id="P2" blockId="28.[831,1476,1007,1670]" lastBlockId="29.[100,700,200,400]"
 pageId="28" lastPageId="29" pageNumber="253" lastPageNumber="254"><taxonomicName
 id="N2" box="[537,634,975,998]" kingdom="Animalia" phylum="Annelida"
 class="Polychaeta" order="Phyllodocida" family="Polynoidae"
 genus="Lamellae" rank="genus" higherTaxonomySource="CoL" pageId="28"
 pageNumber="253">Lamellae</taxonomicName>
   adnate,   <emphasis id="E2" italics="true">crowded</emphasis>, spores <quantity
 id="Q1" unit="mm" value="7" pageId="28" pageNumber="253">7 mm</quantity> <pageBreakToken
 id="B1" pageId="29" pageNumber="254" start="start">long</pageBreakToken>.</paragraph>
<caption id="C1" pageId="29" pageNumber="254"><paragraph id="P3"
 blockId="29.[100,700,500,560]" pageId="29" pageNumber="254">Fig. 3. <emphasis
 id="E3" italics="true">Cortinarius subanomalus</emphasis>.</paragraph><paragraph
 id="P4"
 blockId="29.[100,700,560,600]"
 pageId="29" pageNumber="254">Scale bar = 1 cm.</paragraph></caption>
</subSubSection>
<subSubSection id="S3" type="materials_examined" pageId="29" pageNumber="254">
<paragraph id="P5" blockId="29.[100,700,620,700]" pageId="29"
 pageNumber="254">Typus: <materialsCitation id="M1" collectionCode="HMAS"
 typeStatus="holotype" country="China" specimenCode="HMAS 123"
 pageId="29" pageNumber="254"><collectingCountry id="CC1" name="China"
 pageId="29" pageNumber="254">China</collectingCountry>, <collectionCode
 id="K1" country="China" pageId="29" pageNumber="254">HMAS</collectionCode> <specimenCode
 id="SC1" collectionCode="HMAS" pageId="29" pageNumber="254">123</specimenCode>, <typeStatus
 id="TS1"
 type="holotype"
 pageId="29" pageNumber="254">holotype</typeStatus></materialsCitation>.</paragraph>
</subSubSection>
<subSubSection id="S4" type="discussion" pageId="29" pageNumber="254">
<paragraph id="P6" blockId="29.[100,700,720,900]" pageId="29"
 pageNumber="254">Compare: <table id="TB1" pageId="29"
 pageNumber="254"><tr><th>Species</th><th>Spores</th></tr><tr><td><emphasis
 id="E4" italics="true">C. anomalus</emphasis></td><td>8 &lt; 10</td></tr></table></paragraph>
<paragraph id="P7" blockId="29.[100,700,920,980]" pageId="29"
 pageNumber="254">See <figureCitation id="F1" httpUri="https://example.org/fig3"
 captionText="Fig. 3" pageId="29" pageNumber="254">Fig. 3</figureCitation>, <bibRefCitation
 id="R1" refString="Liu 2020. Mycosphere." year="2020" pageId="29"
 pageNumber="254">Liu 2020</bibRefCitation> and <treatmentCitation
 id="TC1" httpUri="http://treatment.plazi.org/id/BBBB" pageId="29"
 pageNumber="254">C. anomalus sensu Liu</treatmentCitation>, <emphasis
 id="E5" pageId="29" pageNumber="254">plain</emphasis> <geologicalTimeScale
 id="G1" pageId="29" pageNumber="254">Holocene</geologicalTimeScale>.</paragraph>
</subSubSection>
</treatment>
</document>
'''

# A Pensoft upload whose pages were never resolved: every pageId is 0.
PENSOFT = '''<?xml version="1.0" encoding="UTF-8"?>
<document docId="BBBB1111" docVersion="6" docLanguage="en" checkinUser="pensoft">
<treatment id="T2" httpUri="http://treatment.plazi.org/id/BBBB1111"
 pageId="0" pageNumber="59" lastPageNumber="59">
<subSubSection id="S5" type="Etymology" pageId="0" pageNumber="59">
<paragraph id="P8" pageId="0" pageNumber="59"><heading id="H2"
 reason="title">Etymology.</heading></paragraph>
<paragraph id="P9" pageId="0" pageNumber="59">Spores 4.5 <normalizedToken
 id="NT1" originalValue="×">x</normalizedToken> 3 <normalizedToken
 id="NT2" originalValue="µm">um</normalizedToken>.</paragraph>
</subSubSection>
<caption pageId="0" pageNumber="59"><paragraph pageId="0"
 pageNumber="59">Figure 1. Habit.</paragraph></caption>
</treatment>
</document>
'''

# A Pensoft upload whose pages were resolved (665 of 5,770 in the local
# cache on 2026-12-16), and one with no language.
PENSOFT_RESOLVED = '''<?xml version="1.0" encoding="UTF-8"?>
<document docId="CCCC2222" docVersion="6" checkinUser="pensoft">
<treatment id="T3" pageId="2" lastPageId="3" pageNumber="27" lastPageNumber="28">
<subSubSection id="S6" type="description" pageId="2" pageNumber="27">
<paragraph id="P10" pageId="2" pageNumber="27">Thallus crustose.</paragraph>
<paragraph id="P11" pageId="2" lastPageId="3" pageNumber="27"
 lastPageNumber="28">Apothecia black.</paragraph>
</subSubSection>
</treatment>
</document>
'''

# An identification key (docType="key"), modelled on Persoonia 54.01.
KEY = '''<?xml version="1.0" encoding="UTF-8"?>
<document docId="DDDD3333" docVersion="4" docType="key" IM.treatments_approvedBy="felipe">
<treatment id="T4" pageId="34" pageNumber="35">
<subSubSection id="S7" type="key" pageId="34" pageNumber="35">
<key id="K0" pageId="34" pageNumber="35">
<keyStep id="KS1" pageId="34" pageNumber="35">
<paragraph id="P12" blockId="34.[129,1474,1213,1294]" pageId="34"
 pageNumber="35"><keyLead
 id="KL1" pageId="34" pageNumber="35">1 Basidiomes stipitate ........ 2</keyLead></paragraph>
<paragraph id="P13" blockId="34.[129,1474,1213,1294]" pageId="34"
 pageNumber="35"><keyLead
 id="KL2" pageId="34" pageNumber="35">1 Basidiomes sessile ........ 3</keyLead></paragraph>
</keyStep>
</key>
</subSubSection>
</treatment>
</document>
'''

NO_IDS = '''<?xml version="1.0" encoding="UTF-8"?>
<document docId="EEEE4444" checkinUser="pensoft">
<treatment><subSubSection type="notes">
<paragraph>No ids here.</paragraph>
</subSubSection></treatment>
</document>
'''


def _read(tmp_path: Path, xml: str,
          languages: Tuple[str, ...] = ()) -> Document:
    path = tmp_path / 'treatment.xml'
    path.write_text(xml, encoding='utf-8')
    return _read_path(path, languages)


def _read_path(path: Path, languages: Tuple[str, ...] = ()) -> Document:
    context = ReadContext(
        doc_id='doc-1', source_pdf=None,
        recorded_at='2026-12-16T00:00:00Z', languages=languages)
    return GgReader().read(path, context)


@pytest.fixture
def curated(tmp_path: Path) -> Document:
    return _read(tmp_path, CURATED)


@pytest.fixture
def pensoft(tmp_path: Path) -> Document:
    return _read(tmp_path, PENSOFT)


def _block(doc: Document, text: str) -> Block:
    found = [b for b in doc.blocks if b.text == text]
    assert len(found) == 1, (text, [b.text for b in doc.blocks])
    return found[0]


def _starting(doc: Document, prefix: str) -> Block:
    found = [b for b in doc.blocks if b.text.startswith(prefix)]
    assert len(found) == 1, (prefix, [b.text for b in doc.blocks])
    return found[0]


def _assertion(block: Block, layer: str) -> Optional[Assertion]:
    found = [a for a in block.assertions if a.layer == layer]
    assert len(found) <= 1, found
    return found[0] if found else None


_Span = Tuple[str, str, str, Dict[str, str]]


def _spans(block: Block) -> List[_Span]:
    """(label, the text it covers, origin, metadata)."""
    return [(s.label, block.text[s.start:s.end], s.origin, dict(s.metadata))
            for s in block.spans]


def _labelled(block: Block, label: str) -> List[_Span]:
    return [s for s in _spans(block) if s[0] == label]


# --- the reader and the document --------------------------------------

def test_reader_meets_the_interface() -> None:
    reader = GgReader()
    assert isinstance(reader, DocumentReader)
    assert (reader.name, reader.version) == ('gg', '1')
    assert reader.source_kind is SourceKind.GG_XML


def test_provenance(curated: Document) -> None:
    p = curated.provenance
    assert curated.doc_id == 'doc-1'
    assert p.source_kind is SourceKind.GG_XML
    assert (p.engine, p.engine_version) == ('goldengate', '7')
    assert (p.reader, p.reader_version) == ('gg', '1')
    assert p.recorded_at == '2026-12-16T00:00:00Z'
    assert p.languages == ('en',)


def test_languages_fall_back_to_the_context(tmp_path: Path) -> None:
    doc = _read(tmp_path, PENSOFT_RESOLVED, languages=('de',))
    assert doc.provenance.languages == ('de',)


def test_round_trip_survives_json(curated: Document) -> None:
    data = json.loads(json.dumps(curated.to_dict()))
    assert Document.from_dict(data) == curated


def test_malformed_xml_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='well-formed'):
        _read(tmp_path, '<document><treatment>')


def test_another_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='GG-XML'):
        _read(tmp_path, '<article><body/></article>')


def test_external_entities_are_not_resolved(tmp_path: Path) -> None:
    secret = tmp_path / 'secret.txt'
    secret.write_text('TOP-SECRET', encoding='utf-8')
    xml = (f'<?xml version="1.0"?>\n'
           f'<!DOCTYPE document [<!ENTITY x SYSTEM "file://{secret}">]>\n'
           f'<document docId="X"><treatment><subSubSection type="notes">'
           f'<paragraph>before &x; after</paragraph>'
           f'</subSubSection></treatment></document>')
    try:
        doc = _read(tmp_path, xml)
    except ValueError:
        return
    assert all('TOP-SECRET' not in b.text for b in doc.blocks)


def test_mods_metadata_is_not_read(curated: Document) -> None:
    assert all('MODS' not in b.text for b in curated.blocks)


# --- blocks -----------------------------------------------------------

def test_blocks_in_reading_order(curated: Document) -> None:
    """The paragraph that holds only a heading makes only the heading;
    the paragraph that holds a table makes its own text, then the
    table."""
    assert [(b.kind, b.text) for b in curated.blocks] == [
        (BlockKind.HEADING, 'Cortinarius subanomalus Xie, sp. nov.'),
        (BlockKind.PARAGRAPH,
         'Lamellae adnate, crowded, spores 7 mm long.'),
        (BlockKind.CAPTION,
         'Fig. 3. Cortinarius subanomalus. Scale bar = 1 cm.'),
        (BlockKind.PARAGRAPH, 'Typus: China, HMAS 123, holotype.'),
        (BlockKind.PARAGRAPH, 'Compare:'),
        (BlockKind.TABLE,
         '<table><tr><th>Species</th><th>Spores</th></tr>'
         '<tr><td>C. anomalus</td><td>8 &lt; 10</td></tr></table>'),
        (BlockKind.PARAGRAPH,
         'See Fig. 3, Liu 2020 and C. anomalus sensu Liu, plain Holocene.'),
    ]


def test_heading_level_comes_from_the_heading(curated: Document) -> None:
    assert curated.blocks[0].level == 2


def test_heading_without_a_level_is_level_one(pensoft: Document) -> None:
    heading = _block(pensoft, 'Etymology.')
    assert (heading.kind, heading.level) == (BlockKind.HEADING, 1)


def test_section_paths_follow_the_headings(curated: Document) -> None:
    assert curated.blocks[0].section_path == ()
    for block in curated.blocks[1:]:
        assert block.section_path == (
            'Cortinarius subanomalus Xie, sp. nov.',)


def test_key_leads_are_key_couplets(tmp_path: Path) -> None:
    doc = _read(tmp_path, KEY)
    assert [(b.kind, b.text) for b in doc.blocks] == [
        (BlockKind.KEY_COUPLET, '1 Basidiomes stipitate ........ 2'),
        (BlockKind.KEY_COUPLET, '1 Basidiomes sessile ........ 3'),
    ]


def test_key_step_without_a_key_is_a_key(tmp_path: Path) -> None:
    """Most keySteps in the local cache (2026-12-16) stand in their
    section with no ``key`` element around them."""
    bare = KEY.replace('<key id="K0" pageId="34" pageNumber="35">', '')
    bare = bare.replace('</key>', '')
    doc = _read(tmp_path, bare)
    assert [b.kind for b in doc.blocks] == [BlockKind.KEY_COUPLET] * 2


def test_table_cells_keep_their_spans(curated: Document) -> None:
    table = curated.blocks[5]
    assert _labelled(table, 'italic') == [
        ('italic', 'C. anomalus', 'plazi-curated',
         {'id': 'E4', 'italics': 'true'})]


# --- assertions -------------------------------------------------------

def test_curated_route_is_the_origin(curated: Document) -> None:
    for block in curated.blocks:
        assert block.assertions
        assert {a.origin for a in block.assertions} == {'plazi-curated'}


def test_pensoft_route_is_the_origin(pensoft: Document) -> None:
    for block in pensoft.blocks:
        assert {a.origin for a in block.assertions} == {'plazi-pensoft'}


def test_treatment_is_the_plazi_treatment_uuid(curated: Document) -> None:
    for block in curated.blocks:
        assert _assertion(block, 'treatment') == Assertion(
            layer='treatment', value='AAAA0000', origin='plazi-curated')


def test_block_label_is_the_section_type_verbatim(
        curated: Document, pensoft: Document) -> None:
    """Pensoft's free-text types stay as written; mapping them to the
    controlled list is a later layer's job."""
    labels = [(_assertion(b, 'block-label') or Assertion('', '', '')).value
              for b in curated.blocks]
    assert labels == ['nomenclature', 'description', 'description',
                      'materials_examined', 'discussion', 'discussion',
                      'discussion']
    etymology = _starting(pensoft, 'Spores')
    assert _assertion(etymology, 'block-label') == Assertion(
        layer='block-label', value='Etymology', origin='plazi-pensoft')


def test_treatment_then_block_label(curated: Document) -> None:
    assert [a.layer for a in curated.blocks[1].assertions] == [
        'treatment', 'block-label']


def test_block_outside_a_section_has_no_block_label(
        pensoft: Document) -> None:
    caption = _block(pensoft, 'Figure 1. Habit.')
    assert caption.kind is BlockKind.CAPTION
    assert _assertion(caption, 'block-label') is None
    assert _assertion(caption, 'treatment') is not None


# --- where each block came from ---------------------------------------

def test_element_is_the_gg_id(curated: Document) -> None:
    assert [b.source.element for b in curated.blocks] == [
        'H1', 'P2', 'C1', 'P5', 'P6', 'TB1', 'P7']


def test_element_without_an_id_is_its_path(tmp_path: Path) -> None:
    doc = _read(tmp_path, NO_IDS)
    assert doc.blocks[0].source.element == (
        '/document/treatment[1]/subSubSection[1]/paragraph[1]')


def test_pages_are_one_based(curated: Document) -> None:
    """Plazi's ``pageId`` is the 0-based page of the article's PDF."""
    assert curated.blocks[1].source.pages == (29, 30)
    assert curated.blocks[3].source.pages == (30,)


def test_boxes_come_from_block_ids(curated: Document) -> None:
    """``blockId`` is ``page.[x0,x1,y0,y1]``; a paragraph that crosses
    a page has a second box in ``lastBlockId``."""
    assert curated.blocks[1].source.boxes == (
        Box(29, 831.0, 1007.0, 1476.0, 1670.0),
        Box(30, 100.0, 200.0, 700.0, 400.0))


def test_heading_box_comes_from_its_box(curated: Document) -> None:
    assert curated.blocks[0].source.boxes == (
        Box(29, 831.0, 686.0, 1474.0, 742.0),)


def test_caption_boxes_come_from_its_paragraphs(curated: Document) -> None:
    assert curated.blocks[2].source.boxes == (
        Box(30, 100.0, 500.0, 700.0, 560.0),
        Box(30, 100.0, 560.0, 700.0, 600.0))


def test_printed_pages(curated: Document) -> None:
    assert curated.blocks[1].source.printed_pages == ('253', '254')
    assert curated.blocks[3].source.printed_pages == ('254',)


def test_unresolved_pensoft_pages_are_unknown(pensoft: Document) -> None:
    """Every ``pageId`` is 0, and every ``pageNumber`` is the article's
    first page: neither is evidence, so neither is recorded."""
    for block in pensoft.blocks:
        assert block.source.pages == ()
        assert block.source.boxes == ()
        assert block.source.printed_pages == ()


def test_resolved_pensoft_pages_are_kept(tmp_path: Path) -> None:
    doc = _read(tmp_path, PENSOFT_RESOLVED)
    first, second = doc.blocks
    assert (first.source.pages, first.source.printed_pages) == (
        (3,), ('27',))
    assert (second.source.pages, second.source.printed_pages) == (
        (3, 4), ('27', '28'))
    assert first.source.boxes == ()


# --- spans ------------------------------------------------------------

def test_spans_carry_gg_names_and_every_attribute(curated: Document) -> None:
    heading = curated.blocks[0]
    assert _labelled(heading, 'taxonomicName') == [
        ('taxonomicName', 'Cortinarius subanomalus', 'plazi-curated',
         {'id': 'N1', 'box': '[831,1100,686,710]', 'kingdom': 'Fungi',
          'rank': 'species', 'genus': 'Cortinarius',
          'species': 'subanomalus', 'authority': 'Xie',
          'pageId': '28', 'pageNumber': '253'})]
    assert _labelled(heading, 'taxonomicNameLabel') == [
        ('taxonomicNameLabel', 'sp. nov.', 'plazi-curated',
         {'id': 'L1', 'rank': 'species', 'pageId': '28',
          'pageNumber': '253'})]


def test_emphasis_becomes_italic_and_bold(curated: Document) -> None:
    heading = curated.blocks[0]
    attributes = {'id': 'E1', 'bold': 'true', 'italics': 'true'}
    assert _labelled(heading, 'italic') == [
        ('italic', 'Cortinarius subanomalus', 'plazi-curated', attributes)]
    assert _labelled(heading, 'bold') == [
        ('bold', 'Cortinarius subanomalus', 'plazi-curated', attributes)]


@pytest.mark.xfail(strict=True,
                   reason='E6-1b-3: source labels and span label set v6')
def test_span_label_set_v6_gives_skol_labels(curated: Document) -> None:
    """GG's names stay on the span; span label set v6 maps them to
    SKOL's, as it does TaxPub's."""
    from skol_classifier.span_label_set import load_span_label_set
    v6 = load_span_label_set('v6')
    heading = curated.blocks[0]
    assert [(s.label, s.label_in(v6)) for s in heading.spans
            if s.label in ('taxonomicName', 'italic', 'bold')] == [
        ('italic', 'italic'), ('bold', 'bold'),
        ('taxonomicName', 'TaxonName')]


def test_emphasis_with_neither_stays_emphasis(curated: Document) -> None:
    block = curated.blocks[6]
    assert _labelled(block, 'emphasis') == [
        ('emphasis', 'plain', 'plazi-curated',
         {'id': 'E5', 'pageId': '29', 'pageNumber': '254'})]


def test_plazi_errors_are_kept_as_plazis(curated: Document) -> None:
    """The descriptive word Lamellae, tagged a polychaete genus from
    the Catalogue of Life (Persoonia 54.07), is Plazi's assertion and is
    kept as such, not corrected."""
    names = _labelled(curated.blocks[1], 'taxonomicName')
    assert [(n[1], n[3]['kingdom'], n[3]['class']) for n in names] == [
        ('Lamellae', 'Animalia', 'Polychaeta')]


def test_span_offsets_survive_collapsed_whitespace(
        curated: Document) -> None:
    block = curated.blocks[1]
    assert _labelled(block, 'italic')[0][1] == 'crowded'
    assert _labelled(block, 'quantity')[0][1] == '7 mm'


def test_page_break_token_is_a_span(curated: Document) -> None:
    assert _labelled(curated.blocks[1], 'pageBreakToken') == [
        ('pageBreakToken', 'long', 'plazi-curated',
         {'id': 'B1', 'pageId': '29', 'pageNumber': '254',
          'start': 'start'})]


def test_materials_citation_and_its_parts(curated: Document) -> None:
    block = curated.blocks[3]
    assert [(s[0], s[1]) for s in _spans(block)
            if s[0] not in ('italic', 'bold')] == [
        ('materialsCitation', 'China, HMAS 123, holotype'),
        ('collectingCountry', 'China'),
        ('collectionCode', 'HMAS'),
        ('specimenCode', '123'),
        ('typeStatus', 'holotype'),
    ]
    citation = _labelled(block, 'materialsCitation')[0][3]
    assert citation['typeStatus'] == 'holotype'
    assert citation['specimenCode'] == 'HMAS 123'


def test_citations(curated: Document) -> None:
    block = curated.blocks[6]
    assert [(s[0], s[1]) for s in _spans(block)] == [
        ('figureCitation', 'Fig. 3'),
        ('bibRefCitation', 'Liu 2020'),
        ('treatmentCitation', 'C. anomalus sensu Liu'),
        ('emphasis', 'plain'),
        ('geologicalTimeScale', 'Holocene'),
    ]
    assert _labelled(block, 'figureCitation')[0][3]['httpUri'] == (
        'https://example.org/fig3')


def test_normalized_token_keeps_the_printed_character(
        pensoft: Document) -> None:
    block = _starting(pensoft, 'Spores')
    assert block.text == 'Spores 4.5 × 3 µm.'
    assert _labelled(block, 'normalizedToken') == [
        ('normalizedToken', '×', 'plazi-pensoft',
         {'id': 'NT1', 'originalValue': '×', 'normalized': 'x'}),
        ('normalizedToken', 'µm', 'plazi-pensoft',
         {'id': 'NT2', 'originalValue': 'µm', 'normalized': 'um'}),
    ]


# --- real Plazi treatments (tests/fixtures/plazi) ---------------------

def test_curated_fixture() -> None:
    doc = _read_path(CURATED_FIXTURE)
    assert {a.origin for b in doc.blocks for a in b.assertions} == {
        'plazi-curated'}
    assert {a.value for _i, a in doc.assertions_for('treatment')} == {
        '03E587A1FFB1E93AFCAF647B8FFD8B92'}
    assert {a.value for _i, a in doc.assertions_for('block-label')} == {
        'nomenclature', 'description', 'biology_ecology',
        'materials_examined', 'discussion'}
    headings = [b for b in doc.blocks if b.kind is BlockKind.HEADING]
    assert [h.level for h in headings] == [2]
    assert headings[0].text.startswith('Cortinarius tabularis')
    # The heading has no box of its own: its paragraph's blockId gives it.
    assert headings[0].source.boxes == (
        Box(30, 816.0, 1838.0, 1459.0, 1894.0),)
    for block in doc.blocks:
        assert set(block.source.pages) <= {30, 31, 32}
        assert block.source.printed_pages
    lamellae = [s for _i, s in doc.spans_for('taxonomicName')
                if dict(s.metadata).get('genus') == 'Lamellae']
    assert lamellae
    assert dict(lamellae[0].metadata)['kingdom'] == 'Animalia'


def test_pensoft_fixture_with_unresolved_pages() -> None:
    doc = _read_path(PENSOFT_FIXTURE)
    assert {a.origin for b in doc.blocks for a in b.assertions} == {
        'plazi-pensoft'}
    assert 'habitat' in {
        a.value for _i, a in doc.assertions_for('block-label')}
    for block in doc.blocks:
        assert block.source.pages == ()
        assert block.source.printed_pages == ()
    assert any('×' in b.text for b in doc.blocks)
    assert len(doc.spans_for('normalizedToken')) == 10


def test_pensoft_fixture_with_no_page_ids() -> None:
    doc = _read_path(PENSOFT_NO_PAGES_FIXTURE)
    headings = [b for b in doc.blocks if b.kind is BlockKind.HEADING]
    assert len(headings) == 8
    assert {h.level for h in headings} == {1}
    assert all(b.source.pages == () for b in doc.blocks)


def test_key_fixture() -> None:
    doc = _read_path(KEY_FIXTURE)
    couplets = [b for b in doc.blocks if b.kind is BlockKind.KEY_COUPLET]
    assert len(couplets) == 38
    assert all(b.source.boxes for b in couplets)
