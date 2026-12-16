# JATS reader into the document model

*Trello: https://trello.com/c/J4Km4m4N (E6-1b).  Created 2026-12-12.*
*Parent: [experiment_6_design_and_implementation_plan.md](experiment_6_design_and_implementation_plan.md) §8.8;
document model: `ingestors/document_model.py` (E6-1a-1); store:
[structure-ocr-runs.md](structure-ocr-runs.md).*

Status: **design accepted 2026-12-12** (operator).  Inline markup
(§3) needs a document-model change, which comes first as its own card
(E6-1b-1); the reader (E6-1b) follows.

## 1. What the reader does

`ingestors/jats_reader.py` reads an `article.xml` in a JATS-family
format (plain JATS or TaxPub) into a `Document`, conforming to
`DocumentReader` (`read(path, context)`), with `SourceKind.JATS`.

* **Blocks, in document order:**

  | JATS element | Block kind |
  |---|---|
  | `title` (article, `sec`, `tp:treatment-sec`) | heading, with its level |
  | `p` | paragraph |
  | `list-item` | list item |
  | `table-wrap` | table |
  | `fig` | figure; its `caption` a caption block |
  | TaxPub identification key | key couplet |
  | `ref` in `ref-list` | list item |

* **Section path:** the headings of the enclosing XML elements.  This
  is not `assign_section_paths`, which takes the headings of the blocks
  before: an untitled section (TaxPub's Holotype) would otherwise land
  under its previous sibling's title.
* **Source span:** the element's path in the XML (local names, `tp:`
  for TaxPub, 1-based position among same-named siblings).  Element
  `id`s are not recorded yet: `SourceSpan` has one `element` field.
* **The reader has its own element-level walk.**
  `jats_xml_to_tagged_blocks` (`ingestors/jats_to_yedda.py`) works a
  whole section at a time, so the reader can't share it; it reuses its
  knowledge instead (the TaxPub namespace, both treatment forms, key
  detection, skipping `object-id`).  The old function's output stays
  exactly as it is: the YEDDA pipeline still uses it.

## 2. Decisions accepted 2026-12-12

1. **Assertion values are the publisher's own vocabulary.**  For
   example `sec-type="description"`, origin `jats-sec-type`, with no
   `label_set`.  Projecting into SKOL labels belongs to the versioned
   label set (E6-0; plan §8.8 item 5).
2. **Treatment membership.**  Every block inside a
   `tp:taxon-treatment` carries an assertion with layer `treatment`
   and the treatment's **ordinal within the document** (1, 2, …) as
   its value, origin `taxpub`.  Start and extent both follow from it.
   An ordinal is available at read time and is stable as long as the
   XML doesn't change; a stable cross-document id is a later layer's
   job.
3. **Inline markup becomes inline spans** over plain block text (§3).
4. **Front and back matter are read:** title, abstract,
   acknowledgements and references.  Each block carries an
   article-part assertion (`front`, `abstract`, `body`, `back`,
   `references`), origin `jats`.
5. **Store records for JATS documents are keyed on `article.xml`.**
   Staleness uses the XML attachment's digest, not the PDF's.  No copy
   of the XML goes in the store; a re-read fetches it from the ingest
   database.
6. **JATS is detected from the XML itself**
   (`ingestors.xml_formats.detect`) when the document has no
   `xml_format`, instead of trusting the field.  Older documents lack
   it: plan §8.8 counted 212 production documents stored as `taxpub`
   against 1,274 carrying both a PDF and XML.  (1,061 of those hold
   Internet Archive DjVuXML, which is not JATS.)

## 3. Inline markup

### The problem

The document model has block-level assertions only.  A block's `text`
is plain text, so a reader that builds it from JATS has to remove the
markup inside each paragraph, and what the markup said is lost.

In TaxPub that markup is much of what SKOL is trying to extract.
Counted on the 23 local JATS documents (all TaxPub), inside block
elements:

| Markup | Count | Meaning |
|---|---|---|
| `tp:taxon-name` | 7,196 | a taxon name |
| `tp:taxon-name-part` | 11,525 | its parts: genus 6,175, species 4,364, family 575, order 378, … |
| `italic` / `bold` | 7,121 / 2,036 | typography |
| `ext-link` | 5,276 | GenBank accessions 4,105 (`ext-link-type="gen"`), DOIs 1,026, URIs 156 |
| `xref` | 2,563 | citations 2,264, figures 304, affiliations 169, tables 48 |
| `named-content` | 548 | Darwin Core: institution codes 285 (e.g. `CBS`), coordinates 142, taxonomy ranks |
| citation parts | ~7,900 names | authors, year, source, volume and pages inside each reference |

So removing the markup would discard, per document, hundreds of taxon
names with their ranks, GenBank accessions, specimen and culture
collection codes, coordinates and citation links: all stated by the
publisher, and all things later layers would otherwise have to infer.

### Options

* **(a) Keep the markup in `text`.**  The block text holds an XML
  fragment.  Every consumer must then parse XML, OCR readers produce
  something else, and the text no longer means the same thing across
  sources.  Not recommended.
* **(b) Print it as markdown in `text`** (`*Amanita*`).  Covers italic
  and bold only; there is no markdown for a taxon name, an accession
  or a citation.  It also mixes the display format into the
  interchange format, which §8.8 item 1 rules out.  Not recommended.
* **(c) Plain text plus inline spans.**  `text` stays plain; each
  block gains a tuple of spans, each a character range of `text` with
  what the source says about it.  **Accepted 2026-12-12.**

### The model change (E6-1b-1)

```python
@dataclasses.dataclass(frozen=True)
class InlineSpan:
    """Part of a block's text that the source marks up.  ``start`` and
    ``end`` index the block's ``text`` (end exclusive)."""

    start: int
    end: int
    label: str          # the source's own: 'tp:taxon-name', 'italic', …
    origin: str         # 'taxpub', 'jats', later 'pdf-font', …
    metadata: Mapping[str, str] = ...   # e.g. {'rank': 'genus'}

Block.spans: Tuple[InlineSpan, ...] = ()
```

* **Offsets are into the block's final text,** after whitespace is
  normalised, so a span is always `text[start:end]`.  Validated on
  construction: `0 <= start < end <= len(text)`.
* **Spans may nest and overlap.**  A taxon name inside italics, and its
  parts inside the name, are separate spans.  They are independent
  statements, so no well-formedness is required.  Order: by `start`,
  then the longer first.
* **Labels follow the existing span layer** (`ingestors/spans.py`,
  `bin/annotate_spans.py`) where the meaning matches:
  * `tp:taxon-name` → `TaxonName`, the same label gnfinder writes.
    TaxPub's names then become silver data for scoring gnfinder on
    the same text.
  * `ext-link-type="doi"` → `DOI`, as particle_detector writes.
  * New labels where there is no existing one: `GenBank`, `xref`
    (metadata: `ref-type`, `rid`), `link`, `italic`, `bold`,
    `superscript`, `subscript`, and the remaining Darwin Core types.
* **Institution codes keep the publisher's statement, all of it**
  (revised 2026-12-14).  The reader records; it never resolves.
  * The span text is the code exactly as printed.
  * The label follows the Darwin Core term the publisher used, so
    institution and collection codes stay apart:
    `dwc:institutional_code` and `dwc:institutionCode` →
    `Institution-code`; `dwc:collectionCode` → `Collection-code`;
    `content-type="institution"` (a full name, not a code) →
    `Institution`.  Never `Fungarium-code`.
  * Metadata keeps the verbatim `content-type`, and the `xlink:href`
    and `xlink:title` when present.
  * In the 23 local documents: 285 `dwc:institutional_code`, 26
    `institution`, no `institutionCode` or `collectionCode` (but
    other publishers and older TaxPub use them).  146 of the codes
    sit in table cells and 28 inside `bold`.
  * **The link is the publisher's guess, not an identity.**  Every
    `xlink:href` points at a legacy grbio.org slug
    (`http://grbio.org/institution/mae-fah-luang-university-culture-collection`),
    not a UUID, so it maps to GRSciColl only by lookup.  Pensoft's
    tagger assigns it by matching the code, and gets some wrong:
    `EFCC` is linked to "Epping Forest Conservation Center", `OSC`
    (a herbarium) to "Culture Collection of Oregon State University".
* **Resolution is a later layer** that reads these spans.  Culture
  collections have their own namespace, managed by the WFCC, and the
  distinction between a culture collection and a fungarium must not
  be lost.  TaxPub's markup doesn't make that distinction (it marks
  both `CBS` and herbarium codes the same way).  The layer:
  * looks the code up in GRSciColl, in both institutions and
    collections (Index Herbariorum entries appear under both);
  * uses the publisher's link and title as one piece of evidence;
  * picks among colliding codes (`M`, `UC`) by context, such as the
    specimen's country and the discipline (mycology, botany,
    microbiology), rather than guessing globally;
  * keeps the verbatim code and records what it resolved to, and how,
    as its own assertion.
  Today skol has the herbarium registry `skol:fungaria` (used by
  `ingestors/particle_detector.py`'s `Fungarium-code`) and only one
  culture-collection label (`CBS-number`).
* **A source for both registries (operator, 2026-12-12):** GBIF's
  GRSciColl has a JSON REST API that covers WDCM culture-collection
  numbers, and a CSV download (https://scientific-collections.gbif.org/faq).
  It also holds herbaria and fungaria, so it could replace or
  supplement the current source of `skol:fungaria`.
* **Metadata carries the attributes worth keeping:**
  * a name part's rank, and its `reg` form when the text is
    abbreviated (*C.* for *Cortinarius*);
  * an `xref`'s target id;
  * a link's `href`.
* **Span decisions, approved with the tests (2026-12-14):**
  1. A name part keeps `rank` and, whenever present, `reg`.
  2. A taxon name keeps its `object-id` children's ids in metadata as
     `object-id:<content-type>` (`object-id:mycobank`,
     `object-id:arpha`); they are not text.
  3. `abbrev content-type="institution"` → `Institution-code`; any
     other `abbrev` → `abbrev`, its expansion as `title`.
  4. Any other `named-content` → `named-content` with its verbatim
     `content-type` (and `specific-use`, which holds the GeoJSON point
     of a `geo-json` coordinate).
  5. `tp:taxon-authority` → `TaxonAuthority`, `tp:taxon-status` →
     `TaxonStatus`.  Origin is `taxpub` exactly for TaxPub elements.
  6. Citation parts are labelled with their element name (`surname`,
     `year`, `source`, …), only inside a citation (`mixed-citation`,
     `element-citation`, `tp:nomenclature-citation`).  A DOI `pub-id`
     → `DOI`.
  7. A table's spans index its HTML text, covering the escaped cell
     text.
  8. Not kept: `id`, `xlink:type`, `name-style`.
  9. Unknown inline elements make no span.
  10. Typography: `italic`, `bold`, `superscript`, `subscript` only
      (no small caps, underline or monospace in the local documents).
  A span never covers surrounding whitespace, and an element with no
  text makes none.  Exact ties keep document order (outer first).
  Reader version 2.
* **Source labels (E6-1b-3, 2026-12-16; reader version 3).**  The
  reader now stores each span under its element's own name, TaxPub's
  with the `tp:` prefix (`tp:taxon-name`, `named-content`, `ext-link`,
  `sup`, `pub-id`, …).  The SKOL labels above are what
  `InlineSpan.label_in(span_label_set)` gives through span label set
  v6 (`skol_classifier/span_label_sets/v6.json`, its own digest, apart
  from the block label set).  v6 reproduces every label version 2
  stored, so a consumer reading through it sees no change; an
  unmapped label gives None.
* **Schema:** `document-model/2`.  `from_dict` keeps reading
  `document-model/1` as blocks with no spans, so the 409 stored local
  records stay loadable.  The markdown printer can render italic and
  bold; other spans don't print.

### Other readers

* **Docling:** the stored `docling.json` files (as we run Docling)
  carry no formatting on text items, so the Docling reader has nothing
  to fill yet.
* **OCR typography:** E6-1c (italic and bold detection) is the planned
  source for OCR documents, with origin `pdf-font` or an image-feature
  origin.  Spans give its output somewhere to live in the model.
* **olmOCR:** its Markdown may mark emphasis; not checked.

### Scope, decided 2026-12-12

1. The model change is its own card, E6-1b-1, done before the reader.
2. The reader emits spans for **everything TaxPub marks** inside
   blocks, not a subset.
3. **Citation parts inside references** (authors, year, source,
   volume, pages, …) are spans from the start.
4. Institution codes: `Institution-code`, `Collection-code` and
   `Institution` with the publisher's link in metadata, as above
   (revised 2026-12-14); resolution is a later layer.

## 4. Store integration

Before E6-1b, `structure_store.plan` returned SKIP for the `jats` route,
the classify pass saw only documents with an `article.pdf`, and a JATS
document with no PDF got no record.  In the local ingest database that
was 12,908 of the 15,477 documents with XML; the rest are 1,274 TaxPub
documents with a PDF and 1,294 Internet Archive DjVu XML files.  Every
XML attachment is named `article.xml`, and a declared `xml_format`
always agrees with `xml_formats.detect`.

### Decisions accepted 2026-12-14

1. **Classify sees documents with an `article.pdf` or an
   `article.xml`.**
2. **The JATS route needs an `article.xml` in a JATS-family format**:
   the declared `xml_format`, or `detect()` when none is declared.  A
   declared non-JATS format (DjVu) is not re-detected.  A document that
   declares TaxPub but has no `article.xml` goes by its PDF.
3. **Records gain `xml_digest` and `xml_format`**, None without JATS
   XML; `pdf_digest` is None without a PDF.  Classify skips a document
   only when both digests are unchanged, so XML that arrives later moves
   the document to the JATS route.
4. **XML in no known format, with no PDF, gets no record.**
5. **`--route jats` (`jats_pass`) runs no engine and no batches.**  It
   copies `article.xml` to a scratch file under `--work-dir`, reads it
   with `JatsReader`, and removes it.  `--shard`, `--doc-ids`, `--limit`
   and `--force` apply.
6. **Only `document.json` is stored; no raw copy of the XML.**  So
   `plan_jats` has no REREAD: it runs when there is no record, the XML
   digest changed, there is no stored model, the last attempt was an
   error, the reader name or version changed, or `--force` is given;
   otherwise it skips.
7. **`ReadContext.source_pdf` is `Optional[Path]` with no default**, so
   "no PDF" is stated.  The JATS pass always passes None; the olmOCR
   reader refuses None.
8. **XML that doesn't parse is an `error` record that keeps its XML
   fields**, so the JATS pass owns it and retries it each run.
9. **The Docling and olmOCR passes leave JATS documents alone**, even
   those with a PDF.  OCRing those PDFs for the E6-eval silver sets
   needs a second record per document; open, not part of E6-1b.
10. **The pass reports `read`, `skipped` and `error` counts**, and never
    writes the ingest database.

### Later: record the formatted form of each XML (operator, 2026-12-12)

Whenever an ingestor downloads XML, it should also record the link to a
formatted form of the same article, ideally the PDF, so that a JATS
document can get its `article.pdf` (and `source_pdf`) and its page
layout can be compared with the XML.  Most JATS sources publish one
(PMC, Pensoft).  Not part of E6-1b; tracked on its own Trello card.

## 5. Testing

* Tests first, as usual: reader tests on small hand-written JATS and
  TaxPub fixtures, then store tests.
* **All 23 local JATS documents are TaxPub.**  Plain JATS (PMC, 77% of
  JATS documents) needs real samples, from production `skol_dev` or
  from PMC's open-access set.
* Silver check after the reader works: TaxPub `tp:taxon-name` spans
  against gnfinder's `TaxonName` spans on the same documents.
