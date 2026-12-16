"""Tests for ingestors/jats_reader.py (E6-1b).

The inputs are small hand-written articles: a TaxPub one with both
treatments in the TaxPub namespace, a plain JATS one in a default
namespace (as PMC's OAI-PMH serves it) whose treatment is the
``sec sec-type="taxon-treatment"`` form, and one that gathers the
inline markup found in the 23 local TaxPub documents.  Inline markup
leaves the text and becomes spans (docs/plans/jats-reader.md §3).
"""
from __future__ import annotations

import functools
import html
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import pytest
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestors.document_model import (  # noqa: E402
    Assertion,
    Block,
    BlockKind,
    Document,
    SourceKind,
)
from ingestors.document_reader import ReadContext  # noqa: E402
from ingestors.jats_reader import JatsReader  # noqa: E402
from skol_classifier.span_label_set import (  # noqa: E402
    SpanLabelSet,
    load_span_label_set,
)

# E6-1b-3: the reader stores TaxPub's and JATS's own span labels, and
# span label set v6 gives SKOL's.  Strict, so each mark comes off
# when the implementation lands.
E6_1B_3 = pytest.mark.xfail(
    strict=True, reason='E6-1b-3: source labels and span label set v6')


TP_NS = 'http://www.plazi.org/taxpub'

TAXPUB = '''<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:tp="http://www.plazi.org/taxpub"
         xmlns:xlink="http://www.w3.org/1999/xlink"
         article-type="research-article" dtd-version="3.0" xml:lang="en">
  <front>
    <journal-meta><journal-title-group><journal-title>MycoKeys
    </journal-title></journal-title-group></journal-meta>
    <article-meta>
      <title-group>
        <article-title>Two new <italic>Sidera</italic>
          species</article-title>
      </title-group>
      <contrib-group><contrib><name><surname>Dai</surname>
        </name></contrib></contrib-group>
      <abstract><p>We describe   two species.</p></abstract>
      <kwd-group><kwd>Polyporales</kwd></kwd-group>
    </article-meta>
  </front>
  <body>
    <sec sec-type="&#xFEFF;Introduction">
      <title>Introduction</title>
      <p>Intro <italic>text</italic>.</p>
      <list list-type="bullet">
        <list-item><p>First point.</p></list-item>
      </list>
      <boxed-text><p>Boxed note.</p></boxed-text>
      <disp-formula>E = mc2</disp-formula>
    </sec>
    <sec sec-type="Taxonomy">
      <title>Taxonomy</title>
      <tp:taxon-treatment>
        <tp:treatment-meta><kwd-group><kwd>Fungi</kwd></kwd-group>
        </tp:treatment-meta>
        <tp:nomenclature>
          <tp:taxon-name>
            <tp:taxon-name-part taxon-name-part-type="genus"
              >Sidera</tp:taxon-name-part>
            <tp:taxon-name-part taxon-name-part-type="species"
              >lunata</tp:taxon-name-part>
            <object-id content-type="arpha">urn:lsid:arpha:1234</object-id>
          </tp:taxon-name>
          <tp:taxon-authority>Y.C. Dai</tp:taxon-authority>,
          <tp:taxon-status>sp. nov.</tp:taxon-status>
          <xref ref-type="fig" rid="F1">Fig. 1</xref>
          <tp:nomenclature-citation-list>
            <tp:nomenclature-citation>
              <tp:taxon-name>Sidera lunata</tp:taxon-name>
              <comment>Mycologia 1: 1</comment>
            </tp:nomenclature-citation>
          </tp:nomenclature-citation-list>
        </tp:nomenclature>
        <tp:treatment-sec sec-type="description">
          <title>Description</title>
          <p>Basidiomata annual.</p>
          <fig id="F1">
            <label>Figure 1.</label>
            <caption><p>Basidiomata of <italic>S. lunata</italic>.</p>
            </caption>
            <graphic xlink:href="f1.jpg"/>
          </fig>
        </tp:treatment-sec>
        <tp:treatment-sec sec-type="Holotype">
          <p>China, CBS 144700.</p>
        </tp:treatment-sec>
      </tp:taxon-treatment>
      <tp:taxon-treatment>
        <tp:nomenclature>
          <tp:taxon-name>Sidera vesiculosa</tp:taxon-name>
        </tp:nomenclature>
        <tp:treatment-sec sec-type="notes">
          <title>Notes</title>
          <p>Similar to <italic>S. lunata</italic>.</p>
        </tp:treatment-sec>
      </tp:taxon-treatment>
    </sec>
    <sec sec-type="key">
      <title>Key to species of Sidera</title>
      <table-wrap content-type="key">
        <table><tbody>
          <tr><td>1</td><td>Hymenium grandinioid</td>
            <td><bold><italic>S. lunata</italic></bold></td></tr>
          <tr><td>&#x2013;</td><td>Hymenium poroid</td>
            <td><bold>2</bold></td></tr>
        </tbody></table>
      </table-wrap>
    </sec>
    <sec>
      <title>Results</title>
      <table-wrap id="T1">
        <label>Table 1.</label>
        <caption><p>Specimens examined.</p></caption>
        <table>
          <thead><tr><th>Species</th><th>Voucher</th></tr></thead>
          <tbody>
            <tr><td><italic>S.  lunata</italic></td><td>CBS 144700</td></tr>
            <tr><td colspan="2">none</td></tr>
          </tbody>
        </table>
        <table-wrap-foot><p>Bold: type.</p></table-wrap-foot>
      </table-wrap>
    </sec>
  </body>
  <back>
    <ack><title>Acknowledgements</title><p>We thank X.</p></ack>
    <ref-list>
      <title>References</title>
      <ref id="B1"><mixed-citation><person-group><name><surname>Dai
        </surname></name></person-group> (2010) Title.
        <source>Mycologia</source> 1: 1&#x2013;10.</mixed-citation></ref>
    </ref-list>
    <fn-group><fn><p>A footnote.</p></fn></fn-group>
  </back>
</article>
'''

PLAIN = '''<?xml version="1.0" encoding="UTF-8"?>
<article xmlns="https://jats.nlm.nih.gov/ns/archiving/1.4/"
         article-type="research-article">
  <front>
    <article-meta>
      <title-group><article-title>A plain article</article-title>
      </title-group>
      <abstract><title>Abstract</title><p>Plain abstract.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec sec-type="methods">
      <label>2</label><title>Methods</title>
      <sec>
        <label>2.1</label><title>Sampling</title>
        <p>We sampled.</p>
      </sec>
    </sec>
    <sec sec-type="taxon-treatment">
      <title>Amanita alba sp. nov.</title>
      <sec sec-type="treatment-description">
        <title>Description</title>
        <p>Pileus <italic>white</italic>.</p>
      </sec>
    </sec>
    <sec>
      <title>Key to the white species</title>
      <p>1 Pileus white ... A. alba</p>
      <p>1&#x2032; Pileus grey ... 2</p>
    </sec>
    <supplementary-material id="S1">
      <label>Supplementary material 1</label>
      <caption><p>Sequences.</p></caption>
    </supplementary-material>
  </body>
  <back>
    <ref-list><ref id="R1"><element-citation>Smith J
      (<year>2001</year>) Fungi.</element-citation></ref></ref-list>
  </back>
</article>
'''


def _read(tmp_path: Path, xml: str, *,
          languages: tuple = ()) -> Document:
    path = tmp_path / 'article.xml'
    path.write_text(xml, encoding='utf-8')
    context = ReadContext(
        doc_id='doc-1', source_pdf=tmp_path / 'article.pdf',
        recorded_at='2026-12-12T00:00:00Z', languages=languages)
    return JatsReader().read(path, context)


@pytest.fixture
def taxpub(tmp_path: Path) -> Document:
    return _read(tmp_path, TAXPUB)


@pytest.fixture
def plain(tmp_path: Path) -> Document:
    return _read(tmp_path, PLAIN)


def _block(doc: Document, text: str) -> Block:
    found = [b for b in doc.blocks if b.text == text]
    assert len(found) == 1, (text, [b.text for b in doc.blocks])
    return found[0]


def _values(block: Block, layer: str) -> List[str]:
    return [a.value for a in block.assertions if a.layer == layer]


def _assertion(block: Block, layer: str) -> Optional[Assertion]:
    found = [a for a in block.assertions if a.layer == layer]
    assert len(found) <= 1, found
    return found[0] if found else None


# --- the document as a whole ------------------------------------------

@E6_1B_3
def test_provenance_of_taxpub(taxpub: Document) -> None:
    p = taxpub.provenance
    assert taxpub.doc_id == 'doc-1'
    assert p.source_kind is SourceKind.JATS
    assert (p.engine, p.engine_version) == ('taxpub', '3.0')
    assert (p.reader, p.reader_version) == ('jats', '3')
    assert p.recorded_at == '2026-12-12T00:00:00Z'
    assert p.languages == ('en',)


def test_provenance_names_the_readers_own_version(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provenance records the reader's ``name`` and ``version``, which
    the store compares with them to decide what to read again."""
    monkeypatch.setattr(JatsReader, 'version', '99')
    p = _read(tmp_path, PLAIN).provenance
    assert (p.reader, p.reader_version) == (JatsReader.name, '99')


def test_provenance_of_plain_jats(tmp_path: Path) -> None:
    """No TaxPub element, no dtd-version and no xml:lang: the engine is
    plain JATS, its version unknown, and the languages the context's."""
    p = _read(tmp_path, PLAIN, languages=('fr',)).provenance
    assert (p.engine, p.engine_version) == ('jats', '')
    assert p.languages == ('fr',)


def test_round_trips(taxpub: Document) -> None:
    assert Document.from_dict(taxpub.to_dict()) == taxpub


@pytest.mark.parametrize('xml', [
    '<html><body><p>not JATS</p></body></html>',
    '<article><body><p>unclosed</body></article>',
])
def test_rejects_what_is_not_jats(tmp_path: Path, xml: str) -> None:
    with pytest.raises(ValueError):
        _read(tmp_path, xml)


# --- blocks, in document order ----------------------------------------

def test_taxpub_blocks_in_order(taxpub: Document) -> None:
    assert [(b.kind, b.text) for b in taxpub.blocks] == [
        (BlockKind.HEADING, 'Two new Sidera species'),
        (BlockKind.PARAGRAPH, 'We describe two species.'),
        (BlockKind.HEADING, 'Introduction'),
        (BlockKind.PARAGRAPH, 'Intro text.'),
        (BlockKind.LIST_ITEM, 'First point.'),
        (BlockKind.PARAGRAPH, 'Boxed note.'),
        (BlockKind.PARAGRAPH, 'E = mc2'),
        (BlockKind.HEADING, 'Taxonomy'),
        (BlockKind.HEADING, 'Sidera lunata Y.C. Dai, sp. nov. Fig. 1'),
        (BlockKind.PARAGRAPH, 'Sidera lunata Mycologia 1: 1'),
        (BlockKind.HEADING, 'Description'),
        (BlockKind.PARAGRAPH, 'Basidiomata annual.'),
        (BlockKind.FIGURE, ''),
        (BlockKind.CAPTION, 'Figure 1. Basidiomata of S. lunata.'),
        (BlockKind.PARAGRAPH, 'China, CBS 144700.'),
        (BlockKind.HEADING, 'Sidera vesiculosa'),
        (BlockKind.HEADING, 'Notes'),
        (BlockKind.PARAGRAPH, 'Similar to S. lunata.'),
        (BlockKind.HEADING, 'Key to species of Sidera'),
        (BlockKind.KEY_COUPLET, '1 Hymenium grandinioid S. lunata'),
        (BlockKind.KEY_COUPLET, '– Hymenium poroid 2'),
        (BlockKind.HEADING, 'Results'),
        (BlockKind.CAPTION, 'Table 1. Specimens examined.'),
        (BlockKind.TABLE,
         '<table><thead><tr><th>Species</th><th>Voucher</th></tr></thead>'
         '<tbody><tr><td>S. lunata</td><td>CBS 144700</td></tr>'
         '<tr><td colspan="2">none</td></tr></tbody></table>'),
        (BlockKind.PARAGRAPH, 'Bold: type.'),
        (BlockKind.HEADING, 'Acknowledgements'),
        (BlockKind.PARAGRAPH, 'We thank X.'),
        (BlockKind.HEADING, 'References'),
        (BlockKind.LIST_ITEM, 'Dai (2010) Title. Mycologia 1: 1–10.'),
        (BlockKind.PARAGRAPH, 'A footnote.'),
    ]


def test_plain_blocks_in_order(plain: Document) -> None:
    assert [(b.kind, b.text) for b in plain.blocks] == [
        (BlockKind.HEADING, 'A plain article'),
        (BlockKind.HEADING, 'Abstract'),
        (BlockKind.PARAGRAPH, 'Plain abstract.'),
        (BlockKind.HEADING, '2 Methods'),
        (BlockKind.HEADING, '2.1 Sampling'),
        (BlockKind.PARAGRAPH, 'We sampled.'),
        (BlockKind.HEADING, 'Amanita alba sp. nov.'),
        (BlockKind.HEADING, 'Description'),
        (BlockKind.PARAGRAPH, 'Pileus white.'),
        (BlockKind.HEADING, 'Key to the white species'),
        (BlockKind.KEY_COUPLET, '1 Pileus white ... A. alba'),
        (BlockKind.KEY_COUPLET, '1′ Pileus grey ... 2'),
        (BlockKind.CAPTION, 'Supplementary material 1 Sequences.'),
        (BlockKind.LIST_ITEM, 'Smith J (2001) Fungi.'),
    ]


def test_skipped_matter_leaves_no_text(taxpub: Document) -> None:
    """Journal metadata, authors, keywords, treatment metadata, object
    ids and graphics are not read."""
    text = ' '.join(b.text for b in taxpub.blocks)
    for absent in ('MycoKeys', 'Polyporales', 'Fungi', 'urn:lsid',
                   'f1.jpg'):
        assert absent not in text
    assert 'Dai' not in taxpub.blocks[0].text


def _words(element: etree._Element) -> Iterator[str]:
    for text in element.itertext():
        yield from re.findall(r'\w+', text)


SKIPPED = {'object-id', 'graphic', 'treatment-meta'}


def _read_words(root: etree._Element) -> Set[str]:
    """The words of body and back, outside the elements the reader
    skips."""
    words: Set[str] = set()
    for part in ('body', 'back'):
        for element in root.iter(f'{{*}}{part}'):
            for skipped in list(element.iter()):
                if (isinstance(skipped.tag, str)
                        and etree.QName(skipped).localname in SKIPPED):
                    skipped.getparent().remove(skipped)
            words.update(_words(element))
    return words


@pytest.mark.parametrize('xml', [TAXPUB, PLAIN], ids=['taxpub', 'plain'])
def test_no_text_is_lost(tmp_path: Path, xml: str) -> None:
    """Every word of the body and back matter lands in some block (a
    table's words inside its markup)."""
    doc = _read(tmp_path, xml)
    read = set(re.findall(r'\w+', ' '.join(
        re.sub(r'<[^>]+>', ' ', b.text) if b.kind is BlockKind.TABLE
        else b.text for b in doc.blocks)))
    root = etree.fromstring(xml.encode('utf-8'))
    assert _read_words(root) - read == set()


# --- headings and section paths ---------------------------------------

def test_heading_levels_follow_nesting(taxpub: Document) -> None:
    """Article title 1; a body or back section 2; a treatment's
    nomenclature one deeper than its section, and its treatment
    sections one deeper again."""
    levels = {b.text: b.level for b in taxpub.blocks
              if b.kind is BlockKind.HEADING}
    assert levels == {
        'Two new Sidera species': 1,
        'Introduction': 2,
        'Taxonomy': 2,
        'Sidera lunata Y.C. Dai, sp. nov. Fig. 1': 3,
        'Description': 4,
        'Sidera vesiculosa': 3,
        'Notes': 4,
        'Key to species of Sidera': 2,
        'Results': 2,
        'Acknowledgements': 2,
        'References': 2,
    }


def test_plain_heading_levels(plain: Document) -> None:
    levels = [b.level for b in plain.blocks if b.kind is BlockKind.HEADING]
    # article, Abstract, 2 Methods, 2.1 Sampling, treatment, its
    # Description, key
    assert levels == [1, 2, 2, 3, 2, 3, 2]


def test_section_paths(taxpub: Document) -> None:
    """The headings of the enclosing XML elements, not of the blocks
    before: Holotype has no title, so its paragraph is not under the
    Description before it, and the footnotes are not references."""
    assert _block(taxpub, 'China, CBS 144700.').section_path == (
        'Two new Sidera species', 'Taxonomy',
        'Sidera lunata Y.C. Dai, sp. nov. Fig. 1')
    assert _block(taxpub, 'Similar to S. lunata.').section_path == (
        'Two new Sidera species', 'Taxonomy', 'Sidera vesiculosa', 'Notes')
    assert _block(taxpub, 'A footnote.').section_path == (
        'Two new Sidera species',)
    assert _block(taxpub, 'Two new Sidera species').section_path == ()


# --- source spans -----------------------------------------------------

def test_source_elements(taxpub: Document) -> None:
    """A block's element is its XML path: local names, ``tp:`` for
    TaxPub, and the 1-based position among same-named siblings for
    every step below the root."""
    assert _block(taxpub, 'China, CBS 144700.').source.element == (
        '/article/body[1]/sec[2]/tp:taxon-treatment[1]/tp:treatment-sec[2]'
        '/p[1]')
    assert _block(taxpub, 'Introduction').source.element == (
        '/article/body[1]/sec[1]/title[1]')
    assert _block(
        taxpub, 'Sidera lunata Y.C. Dai, sp. nov. Fig. 1').source.element == (
        '/article/body[1]/sec[2]/tp:taxon-treatment[1]/tp:nomenclature[1]')
    assert _block(
        taxpub, '– Hymenium poroid 2').source.element == (
        '/article/body[1]/sec[3]/table-wrap[1]/table[1]/tbody[1]/tr[2]')


@pytest.mark.parametrize('xml', [TAXPUB, PLAIN], ids=['taxpub', 'plain'])
def test_every_element_path_resolves(tmp_path: Path, xml: str) -> None:
    """Each block's path finds exactly one element in the XML."""
    doc = _read(tmp_path, xml)
    root = etree.fromstring(xml.encode('utf-8'))
    default = etree.QName(root).namespace
    for block in doc.blocks:
        element = block.source.element
        assert element, block
        steps = []
        for step in element.strip('/').split('/'):
            prefix = 'tp' if step.startswith('tp:') else 'j'
            steps.append(f'{prefix}:{step[3:]}' if prefix == 'tp'
                         else f'j:{step}' if default else step)
        namespaces = {'tp': TP_NS}
        if default:
            namespaces['j'] = default
        found = root.xpath('/' + '/'.join(steps), namespaces=namespaces)
        assert len(found) == 1, element


# --- assertions -------------------------------------------------------

def test_article_parts(taxpub: Document) -> None:
    def part(text: str) -> List[str]:
        return _values(_block(taxpub, text), 'article')

    assert part('Two new Sidera species') == ['front']
    assert part('We describe two species.') == ['abstract']
    assert part('Intro text.') == ['body']
    assert part('Bold: type.') == ['body']
    assert part('We thank X.') == ['back']
    assert part('References') == ['references']
    assert part('Dai (2010) Title. Mycologia 1: 1–10.') == ['references']
    assert part('A footnote.') == ['back']
    assert all(a.origin == 'jats' for b in taxpub.blocks
               for a in b.assertions if a.layer == 'article')


def test_every_block_has_one_article_part(taxpub: Document) -> None:
    assert all(len(_values(b, 'article')) == 1 for b in taxpub.blocks)


def test_sec_type_labels_are_verbatim(taxpub: Document) -> None:
    """The publisher's sec-type, with only a byte-order mark and
    surrounding space removed; case is kept.  No label set."""
    label = _assertion(_block(taxpub, 'Intro text.'), 'block-label')
    assert label == Assertion(layer='block-label', value='Introduction',
                              origin='jats-sec-type')
    holotype = _assertion(_block(taxpub, 'China, CBS 144700.'),
                          'block-label')
    assert holotype is not None and holotype.value == 'Holotype'


def test_innermost_sec_type_wins(taxpub: Document) -> None:
    """Description sits inside sec-type Taxonomy; only the innermost
    label is asserted."""
    assert _values(_block(taxpub, 'Basidiomata annual.'),
                   'block-label') == ['description']
    assert _values(_block(taxpub, 'Taxonomy'), 'block-label') == [
        'Taxonomy']


def test_nomenclature_is_labelled(taxpub: Document) -> None:
    for text in ('Sidera lunata Y.C. Dai, sp. nov. Fig. 1',
                 'Sidera lunata Mycologia 1: 1', 'Sidera vesiculosa'):
        assert _assertion(_block(taxpub, text), 'block-label') == Assertion(
            layer='block-label', value='nomenclature', origin='taxpub')


def test_unlabelled_sections_assert_nothing(taxpub: Document) -> None:
    assert _values(_block(taxpub, 'Results'), 'block-label') == []
    assert _values(_block(taxpub, 'We thank X.'), 'block-label') == []


def test_key_section_label(taxpub: Document) -> None:
    assert _values(_block(taxpub, '1 Hymenium grandinioid S. lunata'),
                   'block-label') == ['key']


def test_taxpub_treatment_ordinals(taxpub: Document) -> None:
    def treatment(text: str) -> Optional[Assertion]:
        return _assertion(_block(taxpub, text), 'treatment')

    first = Assertion(layer='treatment', value='1', origin='taxpub')
    second = Assertion(layer='treatment', value='2', origin='taxpub')
    for text in ('Sidera lunata Y.C. Dai, sp. nov. Fig. 1',
                 'Sidera lunata Mycologia 1: 1', 'Description',
                 'Basidiomata annual.', '',
                 'Figure 1. Basidiomata of S. lunata.',
                 'China, CBS 144700.'):
        assert treatment(text) == first, text
    for text in ('Sidera vesiculosa', 'Notes', 'Similar to S. lunata.'):
        assert treatment(text) == second, text
    for text in ('Taxonomy', 'Intro text.', 'Key to species of Sidera',
                 'We thank X.'):
        assert treatment(text) is None, text


def test_jats_treatment_form(plain: Document) -> None:
    """``sec sec-type="taxon-treatment"``: membership from the sec-type,
    and its children's sec-types verbatim, prefix and all."""
    membership = Assertion(layer='treatment', value='1',
                           origin='jats-sec-type')
    for text in ('Amanita alba sp. nov.', 'Description', 'Pileus white.'):
        assert _assertion(_block(plain, text), 'treatment') == membership
    assert _values(_block(plain, 'Amanita alba sp. nov.'),
                   'block-label') == ['taxon-treatment']
    assert _values(_block(plain, 'Pileus white.'),
                   'block-label') == ['treatment-description']
    assert _assertion(_block(plain, 'We sampled.'), 'treatment') is None


def test_ordinals_count_both_forms(tmp_path: Path) -> None:
    """A TaxPub treatment after a sec-type one is the second."""
    xml = TAXPUB.replace(
        '<sec sec-type="Taxonomy">',
        '<sec sec-type="taxon-treatment"><title>Earlier</title>'
        '<p>First treatment.</p></sec><sec sec-type="Taxonomy">')
    doc = _read(tmp_path, xml)
    assert _values(_block(doc, 'First treatment.'), 'treatment') == ['1']
    assert _values(_block(doc, 'Basidiomata annual.'), 'treatment') == ['2']
    assert _values(_block(doc, 'Notes'), 'treatment') == ['3']


# --- inline spans -----------------------------------------------------

SPANS = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:tp="http://www.plazi.org/taxpub"
         xmlns:xlink="http://www.w3.org/1999/xlink"
         dtd-version="3.0" xml:lang="en">
  <front><article-meta><title-group>
    <article-title>Spans</article-title>
  </title-group></article-meta></front>
  <body>
    <p>Holotype <named-content content-type="dwc:institutional_code"
      xlink:title="Mae Fah Luang University Culture Collection"
      xlink:href="http://grbio.org/institution/mae-fah-luang-university-culture-collection"
      >MFLUCC</named-content> 17-0001, at <named-content
      content-type="dwc:verbatimCoordinates"><named-content
      content-type="geo-json"
      specific-use="{&quot;type&quot;:&quot;Point&quot;,&quot;coordinates&quot;:[97.633333,23.8]}"
      id="NCID0E1">23&#xB0;48&apos;N, 97&#xB0;38&apos;E</named-content></named-content>;
      kept in <named-content content-type="dwc:institutionCode"
      >NY</named-content>, <named-content content-type="dwc:collectionCode"
      >BPI</named-content> and the <named-content content-type="institution"
      xlink:type="simple"
      xlink:href="http://grbio.org/institution/american-type-culture-collection"
      >American Type Culture Collection</named-content>.</p>
    <p>ITS <ext-link ext-link-type="gen" xlink:type="simple"
      xlink:href="http://www.ncbi.nlm.nih.gov/nuccore/MK000001"
      >MK000001</ext-link>, see <ext-link ext-link-type="doi"
      xlink:href="https://doi.org/10.3897/mycokeys.1.1"
      >10.3897/mycokeys.1.1</ext-link> and <ext-link ext-link-type="uri"
      xlink:href="https://www.mycobank.org">MycoBank</ext-link>;
      <abbrev xlink:title="Maximum-Likelihood" id="ABBRID1">ML</abbrev>
      at 25 &#xB0;C, 10<sup>5</sup> spores, H<sub>2</sub>O; voucher
      <abbrev content-type="institution"
      xlink:title="Herbarium of the College of Life Science, Capital Normal University"
      >BJTC</abbrev> (<xref ref-type="bibr" rid="B1">Dai 2010</xref>).</p>
    <p>Compare <italic><tp:taxon-name><object-id
      content-type="arpha">9EE9</object-id><tp:taxon-name-part
      taxon-name-part-type="genus" reg="Lophodermium">L.</tp:taxon-name-part>
      <tp:taxon-name-part taxon-name-part-type="species"
      reg="calceolatum">calceolatum</tp:taxon-name-part><object-id
      content-type="mycobank" xlink:type="simple">861483</object-id
      ></tp:taxon-name></italic> (<year>2020</year>) with
      <foo-bar>plain</foo-bar> <italic> spaced </italic><bold> </bold>.</p>
    <table-wrap id="T1">
      <table><tbody><tr>
        <td><italic>S. lunata</italic> &lt;5</td>
        <td><named-content content-type="dwc:institutional_code"
          >CBS</named-content> 144700</td>
        <td><bold>&lt;5 &#xB5;m</bold></td>
      </tr></tbody></table>
    </table-wrap>
  </body>
  <back>
    <ref-list><ref id="B1"><mixed-citation><person-group
      person-group-type="author"><name name-style="western"
      ><surname>Dai</surname><given-names>YC</given-names></name>, <name
      ><surname>Cui</surname><given-names>BK</given-names></name
      ></person-group> (<year>2010</year>) <article-title>Two
      <italic>Sidera</italic></article-title>. <source>Mycologia</source>
      <volume>1</volume>(<issue>2</issue>): <fpage>1</fpage>&#x2013;<lpage
      >10</lpage>. <pub-id pub-id-type="doi">10.1/x</pub-id
      ></mixed-citation></ref></ref-list>
  </back>
</article>
"""

_Span = Tuple[str, str, str, Dict[str, str]]


@pytest.fixture
def spans(tmp_path: Path) -> Document:
    return _read(tmp_path, SPANS)


@functools.lru_cache(maxsize=None)
def _v6() -> SpanLabelSet:
    return load_span_label_set('v6')


def _spans(block: Block) -> List[_Span]:
    """(SKOL label under span label set v6, the text it covers, origin,
    metadata), in the block's order: by start, then longer first, then
    document order."""
    return [(str(s.label_in(_v6())), block.text[s.start:s.end], s.origin,
             dict(s.metadata))
            for s in block.spans]


def _stored(block: Block) -> List[Tuple[str, str]]:
    """(the label the reader stored, the text it covers)."""
    return [(s.label, block.text[s.start:s.end]) for s in block.spans]


def _starting(doc: Document, prefix: str) -> Block:
    found = [b for b in doc.blocks if b.text.startswith(prefix)]
    assert len(found) == 1, (prefix, [b.text for b in doc.blocks])
    return found[0]


GRBIO = 'http://grbio.org/institution/'


@E6_1B_3
def test_institution_codes_keep_the_publishers_statement(
        spans: Document) -> None:
    """The label follows the Darwin Core term; the content-type, link
    and title are kept verbatim.  Coordinates and other named content
    keep their content-type under the label ``named-content``, nested
    ones each as their own span; ``id`` and ``xlink:type`` are not
    kept."""
    block = _starting(spans, 'Holotype')
    assert block.text == (
        "Holotype MFLUCC 17-0001, at 23°48'N, 97°38'E; kept in NY, BPI "
        "and the American Type Culture Collection.")
    assert _spans(block) == [
        ('Institution-code', 'MFLUCC', 'jats', {
            'content-type': 'dwc:institutional_code',
            'title': 'Mae Fah Luang University Culture Collection',
            'href': GRBIO + 'mae-fah-luang-university-culture-collection'}),
        ('named-content', "23°48'N, 97°38'E", 'jats', {
            'content-type': 'dwc:verbatimCoordinates'}),
        ('named-content', "23°48'N, 97°38'E", 'jats', {
            'content-type': 'geo-json',
            'specific-use':
                '{"type":"Point","coordinates":[97.633333,23.8]}'}),
        ('Institution-code', 'NY', 'jats', {
            'content-type': 'dwc:institutionCode'}),
        ('Collection-code', 'BPI', 'jats', {
            'content-type': 'dwc:collectionCode'}),
        ('Institution', 'American Type Culture Collection', 'jats', {
            'content-type': 'institution',
            'href': GRBIO + 'american-type-culture-collection'}),
    ]


@E6_1B_3
def test_links_references_abbreviations_and_scripts(
        spans: Document) -> None:
    """ext-link by type (GenBank, DOI, otherwise link), xref with its
    target, abbrev with its expansion, superscript and subscript.  An
    abbrev the publisher marks as an institution is an institution
    code."""
    block = _starting(spans, 'ITS')
    assert block.text == (
        'ITS MK000001, see 10.3897/mycokeys.1.1 and MycoBank; ML at 25 °C, '
        '105 spores, H2O; voucher BJTC (Dai 2010).')
    assert _spans(block) == [
        ('GenBank', 'MK000001', 'jats', {
            'ext-link-type': 'gen',
            'href': 'http://www.ncbi.nlm.nih.gov/nuccore/MK000001'}),
        ('DOI', '10.3897/mycokeys.1.1', 'jats', {
            'ext-link-type': 'doi',
            'href': 'https://doi.org/10.3897/mycokeys.1.1'}),
        ('link', 'MycoBank', 'jats', {
            'ext-link-type': 'uri', 'href': 'https://www.mycobank.org'}),
        ('abbrev', 'ML', 'jats', {'title': 'Maximum-Likelihood'}),
        ('superscript', '5', 'jats', {}),
        ('subscript', '2', 'jats', {}),
        ('Institution-code', 'BJTC', 'jats', {
            'content-type': 'institution',
            'title': 'Herbarium of the College of Life Science, '
                     'Capital Normal University'}),
        ('xref', 'Dai 2010', 'jats', {'ref-type': 'bibr', 'rid': 'B1'}),
    ]


@E6_1B_3
def test_taxon_names_nest_and_keep_their_ids(spans: Document) -> None:
    """A name inside italics, and its parts inside the name, are
    separate spans; exact ties keep document order.  A part keeps its
    rank and its ``reg`` (the unabbreviated form); the name keeps the
    identifiers its ``object-id`` children give, which are not text.
    Whitespace inside an element is not part of its span, an element
    with no text has none, and markup the reader doesn't know (here
    ``foo-bar``, and a citation part outside a citation) has none."""
    block = _starting(spans, 'Compare')
    assert block.text == 'Compare L. calceolatum (2020) with plain spaced .'
    assert _spans(block) == [
        ('italic', 'L. calceolatum', 'jats', {}),
        ('TaxonName', 'L. calceolatum', 'taxpub', {
            'object-id:arpha': '9EE9', 'object-id:mycobank': '861483'}),
        ('TaxonName-part', 'L.', 'taxpub', {
            'rank': 'genus', 'reg': 'Lophodermium'}),
        ('TaxonName-part', 'calceolatum', 'taxpub', {
            'rank': 'species', 'reg': 'calceolatum'}),
        ('italic', 'spaced', 'jats', {}),
    ]


@E6_1B_3
def test_table_spans_index_the_html(spans: Document) -> None:
    """A table's text is HTML, so its spans cover the escaped cell
    text: never a tag, and unescaped it is the element's text."""
    block = next(b for b in spans.blocks if b.kind is BlockKind.TABLE)
    assert block.text == (
        '<table><tbody><tr><td>S. lunata &lt;5</td><td>CBS 144700</td>'
        '<td>&lt;5 µm</td></tr></tbody></table>')
    assert _spans(block) == [
        ('italic', 'S. lunata', 'jats', {}),
        ('Institution-code', 'CBS', 'jats', {
            'content-type': 'dwc:institutional_code'}),
        ('bold', '&lt;5 µm', 'jats', {}),
    ]
    assert [html.unescape(text) for _, text, _, _ in _spans(block)] == [
        'S. lunata', 'CBS', '<5 µm']


@E6_1B_3
def test_citation_parts(spans: Document) -> None:
    """Every part of a reference is a span labelled with its element
    name, the space read between glued fields outside both.  A DOI
    ``pub-id`` is a DOI."""
    block = _starting(spans, 'Dai YC')
    assert block.text == (
        'Dai YC, Cui BK (2010) Two Sidera. Mycologia 1(2): 1–10. 10.1/x')
    assert _spans(block) == [
        ('person-group', 'Dai YC, Cui BK', 'jats', {
            'person-group-type': 'author'}),
        ('name', 'Dai YC', 'jats', {}),
        ('surname', 'Dai', 'jats', {}),
        ('given-names', 'YC', 'jats', {}),
        ('name', 'Cui BK', 'jats', {}),
        ('surname', 'Cui', 'jats', {}),
        ('given-names', 'BK', 'jats', {}),
        ('year', '2010', 'jats', {}),
        ('article-title', 'Two Sidera', 'jats', {}),
        ('italic', 'Sidera', 'jats', {}),
        ('source', 'Mycologia', 'jats', {}),
        ('volume', '1', 'jats', {}),
        ('issue', '2', 'jats', {}),
        ('fpage', '1', 'jats', {}),
        ('lpage', '10', 'jats', {}),
        ('DOI', '10.1/x', 'jats', {'pub-id-type': 'doi'}),
    ]


@E6_1B_3
def test_nomenclature_heading_spans(taxpub: Document) -> None:
    """The heading's name, authority, status and figure reference; a
    name with no ``reg`` keeps only its rank."""
    block = _block(taxpub, 'Sidera lunata Y.C. Dai, sp. nov. Fig. 1')
    assert _spans(block) == [
        ('TaxonName', 'Sidera lunata', 'taxpub', {
            'object-id:arpha': 'urn:lsid:arpha:1234'}),
        ('TaxonName-part', 'Sidera', 'taxpub', {'rank': 'genus'}),
        ('TaxonName-part', 'lunata', 'taxpub', {'rank': 'species'}),
        ('TaxonAuthority', 'Y.C. Dai', 'taxpub', {}),
        ('TaxonStatus', 'sp. nov.', 'taxpub', {}),
        ('xref', 'Fig. 1', 'jats', {'ref-type': 'fig', 'rid': 'F1'}),
    ]


@E6_1B_3
def test_taxpub_spans_by_block(taxpub: Document) -> None:
    """Spans land in the block that holds the element, at its offset
    in that block's text (a caption's label and caption together; a
    key row's cells together)."""
    expected: Dict[str, List[_Span]] = {
        'Two new Sidera species': [('italic', 'Sidera', 'jats', {})],
        'Intro text.': [('italic', 'text', 'jats', {})],
        'Sidera lunata Mycologia 1: 1': [
            ('TaxonName', 'Sidera lunata', 'taxpub', {}),
            ('comment', 'Mycologia 1: 1', 'jats', {})],
        'Figure 1. Basidiomata of S. lunata.': [
            ('italic', 'S. lunata', 'jats', {})],
        'Sidera vesiculosa': [
            ('TaxonName', 'Sidera vesiculosa', 'taxpub', {})],
        'Similar to S. lunata.': [('italic', 'S. lunata', 'jats', {})],
        '1 Hymenium grandinioid S. lunata': [
            ('bold', 'S. lunata', 'jats', {}),
            ('italic', 'S. lunata', 'jats', {})],
        '– Hymenium poroid 2': [('bold', '2', 'jats', {})],
        'Dai (2010) Title. Mycologia 1: 1–10.': [
            ('person-group', 'Dai', 'jats', {}),
            ('name', 'Dai', 'jats', {}),
            ('surname', 'Dai', 'jats', {}),
            ('source', 'Mycologia', 'jats', {})],
    }
    for text, found in expected.items():
        assert _spans(_block(taxpub, text)) == found, text
    table = next(b for b in taxpub.blocks if b.kind is BlockKind.TABLE)
    assert _spans(table) == [('italic', 'S. lunata', 'jats', {})]
    assert _block(taxpub, 'Figure 1. Basidiomata of S. lunata.').spans[
        0].start == len('Figure 1. Basidiomata of ')
    unmarked = set(expected) | {
        'Sidera lunata Y.C. Dai, sp. nov. Fig. 1', table.text}
    assert all(b.spans == () for b in taxpub.blocks
               if b.text not in unmarked)


@E6_1B_3
def test_plain_jats_spans(plain: Document) -> None:
    """A default namespace changes nothing."""
    assert _spans(_block(plain, 'Pileus white.')) == [
        ('italic', 'white', 'jats', {})]
    assert _spans(_block(plain, 'Smith J (2001) Fungi.')) == [
        ('year', '2001', 'jats', {})]


@E6_1B_3
@pytest.mark.parametrize('xml', [TAXPUB, PLAIN, SPANS],
                         ids=['taxpub', 'plain', 'spans'])
def test_every_span_is_trimmed_text(tmp_path: Path, xml: str) -> None:
    """No span is empty or starts or ends with whitespace, the origin
    is ``taxpub`` exactly for TaxPub's own elements, which keep their
    ``tp:`` prefix, and v6 maps every span the reader makes."""
    doc = _read(tmp_path, xml)
    for block in doc.blocks:
        for span in block.spans:
            covered = block.text[span.start:span.end]
            assert covered and covered == covered.strip(), (block, span)
            assert (span.origin == 'taxpub') == (
                span.label.startswith('tp:')), span
            assert span.label_in(_v6()) is not None, span


# --- the labels the reader stores (E6-1b-3) -------------------------

@E6_1B_3
def test_stored_labels_are_the_publishers_elements(spans: Document) -> None:
    """Each span is stored under its element's own name, TaxPub's with
    the ``tp:`` prefix; the distinctions SKOL's labels draw (GenBank or
    DOI, institution or collection) stay in the metadata."""
    assert _stored(_starting(spans, 'Holotype')) == [
        ('named-content', 'MFLUCC'),
        ('named-content', "23°48'N, 97°38'E"),
        ('named-content', "23°48'N, 97°38'E"),
        ('named-content', 'NY'),
        ('named-content', 'BPI'),
        ('named-content', 'American Type Culture Collection'),
    ]
    assert _stored(_starting(spans, 'ITS')) == [
        ('ext-link', 'MK000001'),
        ('ext-link', '10.3897/mycokeys.1.1'),
        ('ext-link', 'MycoBank'),
        ('abbrev', 'ML'),
        ('sup', '5'),
        ('sub', '2'),
        ('abbrev', 'BJTC'),
        ('xref', 'Dai 2010'),
    ]
    assert _stored(_starting(spans, 'Compare')) == [
        ('italic', 'L. calceolatum'),
        ('tp:taxon-name', 'L. calceolatum'),
        ('tp:taxon-name-part', 'L.'),
        ('tp:taxon-name-part', 'calceolatum'),
        ('italic', 'spaced'),
    ]
    assert _stored(_starting(spans, 'Dai YC'))[-1] == ('pub-id', '10.1/x')


@E6_1B_3
def test_stored_labels_of_a_nomenclature_heading(taxpub: Document) -> None:
    block = _block(taxpub, 'Sidera lunata Y.C. Dai, sp. nov. Fig. 1')
    assert _stored(block) == [
        ('tp:taxon-name', 'Sidera lunata'),
        ('tp:taxon-name-part', 'Sidera'),
        ('tp:taxon-name-part', 'lunata'),
        ('tp:taxon-authority', 'Y.C. Dai'),
        ('tp:taxon-status', 'sp. nov.'),
        ('xref', 'Fig. 1'),
    ]


def test_spans_round_trip(spans: Document) -> None:
    assert any(b.spans for b in spans.blocks)
    assert Document.from_dict(spans.to_dict()) == spans
