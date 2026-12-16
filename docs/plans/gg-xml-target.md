# GG-XML as the target format for Experiment 6

Status: **§3 accepted by the operator 2026-12-14.**  The document model
stays the working store; GG-XML is the target vocabulary and the
exchange format.  Nothing here is implemented yet.

## 1. The question

SKOL will eventually push treatments to Plazi, which takes GoldenGATE
XML (GG-XML).  SKOL will also pull treatments from Plazi for the core
UI.  The proposal is that GG-XML is the target internal format for all
of Experiment 6.  This raises five questions:

1. Is there a formal definition of GG-XML?
2. Is TaxPub → GG-XML automatic, or does it need human judgement?
3. When should SKOL skip its own processing and take Plazi's GG-XML?
4. Does GG-XML carry everything the SKOL UI uses?  If not, what else
   do we need alongside it?
5. Should GG-XML be the *internal* format, or the target vocabulary and
   exchange format?

## 2. Findings

### 2.1 There is no normative definition

| Source | What it is | Use to SKOL |
|---|---|---|
| [plazi/treatments-xml](https://github.com/plazi/treatments-xml) README, "GateKeeper rules" | The 16 checks a document must pass before Plazi exports it as linked data (missing rank, authority, kingdom, order or family; broken treatment boundaries; missing nomenclature; spurious or mingled treatments; broken reference groups) | **Acceptance criteria for anything SKOL pushes** |
| [plazi/arcadia-project](https://github.com/plazi/arcadia-project) `treatment_processing_specifications.md` | Plazi's own QC specification: article metadata, treatment boundaries, nomenclature section, taxon name, status label, diagnosis or description sub-section; for a new taxon, a delimited material citation, holotype status and collection code | The minimum a treatment must carry |
| [plazi/gg2rdf](https://github.com/plazi/gg2rdf) `src/gg2rdf.ts` | The consumer that turns GG-XML into Plazi's linked data | The elements and attributes that actually matter downstream (§2.6) |
| [plazi/ggxml2taxpub](https://github.com/plazi/ggxml2taxpub) `profiling/*.rnc`, `*.sch` | A RELAX NG grammar *inferred from a 500-document sample* and three Schematron nesting rules | Descriptive only.  The README calls the grammar "a formal expression of the de facto schema" |
| GoldenGATE Imagine and GoldenGATE Server (Java, `plazi/GoldenGATE-*`) | The software that writes GG-XML | The true definition, but only in code |

GG-XML is an open vocabulary.  Pensoft imports pass JATS elements
straight through (`named-content`, `ext-link`, `label` all occur in
GG-XML from Plazi), and section types are free text (§2.3).  Plazi's
GG→TaxPub converter is lossy: it reduces every `taxonomicName` to
`normalize-space(.)` and drops every attribute.  Reverse-engineering
it therefore tells us little about the TaxPub → GG direction.

### 2.2 TaxPub → GG-XML is automatic; PDF → GG-XML is where the judgement goes

Plazi has two routes in, and they produce different GG-XML.

**The Pensoft route is automatic.**  Pensoft checks documents in itself
(`checkinUser="pensoft"`).  This is true even for a 2026 MycoKeys
article.  The evidence:

- Treatment counts match exactly.  Plazi holds 18 of our 23 local
  MycoKeys and IMA Fungus articles, and for every one of the 18 its
  treatment count equals the article's `tp:taxon-treatment` count.
- No curator has signed anything off.  There are no `IM.*_approvedBy`
  marks.
- Pages are not resolved.  Every element has `pageId="0"` and the
  article's first page as `pageNumber`.
- Section types are the author's headings, verbatim (§2.3).

**What the Pensoft route adds to the TaxPub:**

- Catalogue of Life (CoL) classification on every `taxonomicName`
  (`kingdom`, `phylum`, `class`, `order`, `family`,
  `higherTaxonomySource="CoL"`);
- CoL and GBIF taxon ids;
- the treatment UUID, LSID and `httpUri`;
- `normalizedToken` for ×, µm and en dashes;
- on recent articles, `materialsCitation` with Darwin Core attributes
  and `ID-GBIF-Occurrence`.  This comes from ARPHA's own
  `tp:material`.

**The PDF route (GoldenGATE Imagine) is curated.**  A curated document
records an approval for each facet.  Example: `IM.bibliography_approvedBy`,
`IM.illustrations_approvedBy`, `IM.materialsCitations_approvedBy`,
`IM.tables_approvedBy`, `IM.taxonomicNames_approvedBy`,
`IM.treatmentCitations_approvedBy`, `IM.treatments_approvedBy`
(Persoonia 54.07).

**Those seven facets are the human judgement SKOL means to automate.**
They line up with the list we were given: treatment boundaries,
names, material citations, sub-section types, references and figures.

**Curated output is not ground truth.**  In that same approved
Persoonia treatment, the descriptive word *Lamellae* is tagged as a
`taxonomicName` with an animal classification (Polychaeta, Polynoidae)
taken from CoL.  Plazi data imported into SKOL still needs SKOL's
checks, and the findings feed `bin/plazi_bug_report.py`.

### 2.3 Section types: 18 controlled, 544 not

Here are fungal treatments in TreatmentBank, counted by `sect.type`
(`srsStats`, 2026-12-14):

- **Curated uploads: 18 types.**  `nomenclature`, `description`,
  `materials_examined`, `reference_group`, `etymology`,
  `distribution`, `discussion`, `diagnosis`, `biology_ecology`,
  `multiple`, `key`, `type_taxon`, `vernacular_names`, `conservation`,
  `bibRefCitationList`, `cultivation`, `synonymic_list`, `taxon_list`.
- **Pensoft uploads: 544 types.**  `notes` and `Notes`;
  `Description` and `description`; `Holotype`, `holotype`, `Typus`
  and `Type`; `Additional specimens exa…` truncated to 24 characters;
  `Culture characteristics`; `GenBank accession number`; and so on.

Two consequences follow:

- **Mapping a heading to the controlled vocabulary is real work, and
  Plazi does not do it on the automatic route.**  That is SKOL value
  even on articles Plazi already holds.
- **The controlled vocabulary is coarser than §8.3 of the E6 plan.**
  Curated uploads have no `habitat`, `host` or `substrate`.  They all
  fall under `biology_ecology`.  `multiple` marks a combined heading
  such as "Diagnosis and description".  SKOL's finer split must be
  kept internally and folded to `biology_ecology` on export, unless
  Plazi agrees to new types.

**Plazi's own list (from Plazi, 2026-12-16).**  Plazi gave the
operator its controlled `subSubSection` types: `biology_ecology`,
`conservation`, `description`, `diagnosis`, `discussion`,
`distribution`, `etymology`, `key`, `materials_examined`, `multiple`,
`nomenclature`, `reference_group`, `synonymic_list`, `taxon_list`,
`type_taxon`, `vernacular_names`.  These are 16 of the 18 measured
above; the other two, `bibRefCitationList` and `cultivation`, occur in
curated uploads but are not on Plazi's list.

**SKOL's label set will be at least as rich as Plazi's list (operator,
2026-12-16)**, so that every SKOL label maps to one Plazi type
unambiguously.  Against v4, a first comparison:

| Fit | Plazi | SKOL v4 |
|---|---|---|
| One to one | `nomenclature`, `description`, `diagnosis`, `etymology`, `materials_examined`, `key` | Nomenclature, Description, Diagnosis, Etymology, Materials-examined, Key |
| Needs a decision | `discussion` | Notes |
| | `reference_group` | Bibliography |
| | `type_taxon` (the type of a higher taxon, e.g. a genus's type species) | Type-designation (specimen types); not the same thing |
| Plazi finer | `distribution`, `biology_ecology` | both under Biology; E6 plan §8.3 splits it |
| No SKOL label | `synonymic_list`, `vernacular_names`, `conservation`, `taxon_list` | none |
| A convention, not a section | `multiple` (a combined heading) | none |
| No Plazi type | none | Materials-and-methods, Phylogeny, New-combinations, Misc-exposition, and the layout labels; these fold on export |

The missing labels belong in the same label-set version as the §8.3
split, so the label set changes once.  The mapping in both directions
lives in the versioned label set (a `gg` section, as v4 has a `jats`
section), not in the reader: readers keep the source's own label, and
a label-set lookup gives the SKOL label (operator, 2026-12-16).
Inline spans have their own versioned file, span label set v6
(`skol_classifier/span_label_sets/v6.json`, E6-1b-3), read through
`InlineSpan.label_in`; it maps `taxonomicName`, `italic` and `bold`
so far, and GG-3a adds the rest.

### 2.4 Coverage

- **Fungi in TreatmentBank: 19 242 treatments.**  By uploader:
  - pensoft 6 861 (MycoKeys 5 029, IMA Fungus 1 180, Biodiversity
    Data Journal 630);
  - curators about 12 200.  `felipe` and `plazi` account for most of
    it: Phytotaxa 7 958, Persoonia 539, Cryptogamie Mycologie 888,
    Zootaxa 686, European Journal of Taxonomy 314, Studies in
    Mycology 193.
  - Mycotaxon, Mycologia, Fungal Diversity and Mycological Progress
    are absent or nearly so (Mycological Progress has 31).
- **Lag.** The three local articles Plazi lacks are the newest:
  MycoKeys 117 and 125 and IMA Fungus 17.  An article that is missing
  today may be present later; `bin/backfill_plazi_uuids.py` already
  re-checks on a schedule.

#### Measured on SKOL's corpus (GG-0, 2026-12-14)

A read-only count of the `plazi` stamps on production `skol_dev`
(49 658 documents).  `bin/backfill_plazi_uuids.py` wrote them in
November and December 2026, and a known article
(10.3114/persoonia.2025.54.07) carries its 23 treatment UUIDs, so they
are current.

| Documents | Count |
|---|---|
| With a DOI | 43 063 |
| Looked up | 42 864 |
| — in Plazi | **2 180 (5.1%)**, holding 12 175 treatments |
| — not in Plazi | 40 684 |
| Lookup failed | 104 |
| Not yet looked up | 95 |
| No DOI (never looked up) | 6 595 |

- **Seven of 73 journals have any article in Plazi:**

  | Journal | Articles in Plazi | Treatments |
  |---|---|---|
  | MycoKeys | 1 802 of 2 041 looked up (88%) | 8 406 |
  | IMA Fungus | 116 (10%) | 1 644 |
  | Cryptogamie, Mycologie | 61 (6%) | 329 |
  | Persoonia (both journal names) | 45 | 912 |
  | Fungal Systematics and Evolution | 2 | 10 |
  | no journal recorded | 154 | 874 |

- **Persoonia: recent issues only.** 41 of the 54 articles with
  `10.3114` DOIs (2025 on) are in Plazi, but only 4 of the 480 with
  `10.3767` DOIs (2017–2024).
- **None at all:** Mycologia (14 182 documents), Journal of Fungi
  (14 066), Mycotaxon (4 298), Mycobiology, Medical Mycology Case
  Reports, and Studies in Mycology (740, all `10.1016/j.simyco` DOIs,
  although Plazi holds 193 Studies in Mycology treatments; probably
  from other years or another DOI series, not checked).
- **By decade:** hits only in the 2010s (235) and 2020s (871), plus
  1 074 undated.  Nothing before 2010.
- **Route (a stand-in):** the stamps don't record the route.  Of the
  documents with TaxPub XML (from Pensoft), 1 037 of 1 269 looked up
  are in Plazi (82%).  MycoKeys is Pensoft-published, so its 1 802
  articles are almost certainly the Pensoft route.  That leaves about
  380 articles for the curated route.  `checkinUser` in each treatment
  (GG-1) gives the exact answer.
- **Plazi's largest curated fungal sources are not in SKOL's corpus
  at all:** Phytotaxa (7 958 treatments), Zootaxa, European Journal of
  Taxonomy and Biodiversity Data Journal.  Plazi could add documents
  to SKOL, not only short-circuit ones SKOL already has.  GG-7
  (BVEYsGxd) harvests them.  **Decision (operator, 2026-12-14):** SKOL
  relies on Plazi's due diligence that the treatment material it
  serves is not copyrightable.  The harvest takes only what Plazi
  serves (treatments and their article metadata), not the publisher's
  full article.  **Figures (operator, 2026-12-14):** figures from Plazi
  are approved, following Plazi's position that most illustrations in
  taxonomic works are not copyrightable (Egloff et al.,
  https://riojournal.com/article/12502/).  A figure that carries a
  licence of its own is recorded with it
  (`docs/approved-licenses.md`, *Illustrations*).  Each harvested
  document's provenance records these decisions.

**What this means:**

- **GG-1** fetches about 12 200 treatment XMLs for 2 180 articles: 3½
  to 7 hours at 1–2 s pacing.
- **GG-5** (short-circuit) would skip processing for 5% of documents
  with a DOI, mostly MycoKeys.
- **Training data for scanned documents:** the curated route holds
  nothing from before 2010 in SKOL's corpus.  Its value for the scans
  is as a model of curated output, not as pairs of scans and
  treatments.

### 2.5 Retrieval

- **Find by article:** `srsStats/stats?FP-pubLnk.articleDoi="<doi>"`.
  `build_search_url` in `bin/backfill_plazi_uuids.py` already does
  this, quotes included (the quotes are load-bearing).
- **Treatment GG-XML:** `GgServer/xml/<treatment uuid>`.  This returns
  a `<document docType="treatment">` holding MODS metadata and one
  `<treatment>`.
- **Article GG-XML:** `GgServer/xml/<masterDocId>` returns 404, so
  SKOL can fetch treatments but **not the whole article** this way.
  The rest of the article (introduction, keys, phylogeny, references
  outside the treatment) needs another route.  **Open.**
- **Where SKOL keeps them (operator, 2026-12-14):** Plazi's treatments
  of articles SKOL already holds are a *reading* of those articles,
  not a source.  They go in `skol_plazi_treatments_inbound`, one
  document per treatment, linked to the ingest documents by DOI
  (GG-1).  Articles SKOL does not hold are ingested into `skol_dev`
  with `source: plazi`, because there Plazi's copy is the only one
  (GG-7).  GG-1 fetches only treatments it does not have yet, plus a
  flag to re-fetch those older than N days.  It fetches treatment XML
  only; the XML carries the figure links for a later card.
- **Bulk:** the full XML history is a git repository,
  `git.ld.plazi.org/plazi/treatments-xml`.  It holds only treatments
  that pass the Gatekeeper.
- **Etiquette:** the server is a small community service.  It refused
  a DOI search while under load ("too many requests like yours").
  Keep to the shared rate-limited client.

### 2.6 What Plazi's linked data reads

These are the parts of GG-XML that gg2rdf reads:

- **Document:** `docId`, `docTitle`, `docAuthor`, `docDate`,
  `docSource`, `masterDocId`, `ID-DOI`, and MODS title, names, parts
  and classification.
- **`taxonomicName`:** `rank`, `kingdom` through `species`, the
  infraspecific ranks, `authority`, `authorityName`, `authorityYear`,
  `baseAuthorityName`, `baseAuthorityYear` and `status`.
- **Citations:** `treatmentCitation` and `treatmentCitationGroup`;
  `subSubSection[@type='reference_group']`; `figureCitation`
  (`httpUri`, `figureDoi`, `captionText`).
- **`materialsCitation`**, which maps to Darwin Core:
  - `specimenCode` → `catalogNumber`
  - `collectionCode` → `collectionCode`
  - `typeStatus`
  - `latitude` and `longitude` → `verbatimLatitude` and `verbatimLongitude`
  - `elevation`
  - `country` and `collectingCountry` → `country`
  - `stateProvince` and `collectingRegion` → `stateProvince`
  - `collectingMunicipality`
  - `county` and `collectingCounty`
  - `location` → `locality`
  - `collectorName` → `recordedBy`
  - `collectingDate` → `eventDate`
  - `collectingMethod` → `samplingProtocol`
  - `accessionNumber` → `associatedSequences`
  - `ID-GBIF-Occurrence`

**`materialsCitation` parts (from Plazi, 2026-12-16).**  Plazi gave
the operator the elements a material citation may contain:
`collectionCode`, `specimenCount`, `specimenCode`, `accessionNumber`,
`collectorNumber`, `typeStatus`, `collectingCountry`,
`collectingRegion`, `collectingMunicipality`, `collectingCounty`,
`location`, `locationDeviation`, `originalDetermination`,
`determinerName`, `collectorName`, `collectingDate`, `collectedFrom`,
`collectingMethod`, `collectingPermit`, `geoCoordinate`, `elevation`,
`geologicalTimeScale`, `backReference`.  All but the last two occur in
SKOL's local cache of 6,617 treatments (2026-12-16); the cache also
has `specimenCodeTemp`, which is not on the list.

This list, plus the Gatekeeper rules, is the working definition of
"GG-XML Plazi can use".

## 3. Recommendation: GG-XML is the target vocabulary and the exchange format, not the working store

**I agree with the goal and propose a narrower form of it.**

### 3.1 Adopt now

- **GG-XML is SKOL's output format and its interchange format.**
  Every E6 result must serialize to GG-XML that passes the Gatekeeper
  rules.
- **Plazi GG-XML is an input.**  A `gg_reader` sits beside the JATS
  reader and imports a treatment's GG-XML into the document model.
- **GG names become the target vocabulary.**  E6 labels with a GG
  equivalent map to it one-to-one: `nomenclature`, `description`,
  `diagnosis`, `materials_examined`, `etymology`, `distribution`,
  `discussion`, `reference_group`, `type_taxon`, `key`;
  `taxonomicName` and its rank attributes; `materialsCitation` and its
  Darwin Core attributes.  A label with no GG equivalent says so in
  the mapping table, and the table says how it folds on export.

### 3.2 Keep the document model as the working store

1. **E6 needs to hold several competing claims; GG-XML holds one
   resolved view.**  E6 layers make overlapping, competing assertions,
   each with an origin and confidence (reader assertions, gnfinder
   against TaxPub, CRF against the treatment detector).  GG-XML's only
   provenance is `_evidence`/`_step` and the per-facet approval marks.
   The Lamellae case is why we need to keep competing claims.
2. **GG-XML has to nest, and standoff spans need not.**  The document
   model's spans can overlap.  On export the writer picks a nesting
   view; that choice is a layer decision, not a property of storage.
3. **The SKOL UI needs character offsets.**  The source context viewer
   indexes rendered text by offsets.  GG-XML has element ids and page
   boxes, not offsets.  SKOL would have to render the text and record
   offsets anyway.
4. **SKOL's sections are finer than Plazi's** (§2.3).  Storing GG-XML
   internally would lose the `habitat`/`host`/`substrate` split, or
   put uncontrolled types into Plazi.
5. **GG-XML has no schema SKOL could validate against.**  Making it
   internal means writing our own GG subset schema.  The document
   model already is that typed contract (`document-model/2`).

### 3.3 The test that keeps this honest

**Round trip:** GG-XML → `gg_reader` → document model → `gg_writer` →
GG-XML.  The output must be equal to the input on every element and
attribute gg2rdf reads (§2.6), on a fixed sample of Plazi fungal
treatments.  At minimum that is one Pensoft-route and one curated
treatment.  If this holds, nothing Plazi has is lost by not storing
GG-XML directly.

## 4. The short-circuit

Look up the article before processing it.  The lookup already exists:
`plazi.uuids` on the ingest doc.

| Plazi has the article via | SKOL does | Why |
|---|---|---|
| Curated route (`IM.*_approvedBy` present) | Import GG-XML as the authority layer and skip extraction.  Still run SKOL's checks and derivations (embeddings, JSON features).  Report disagreements to Plazi | Human judgement is already spent; SKOL adds checking, not extraction |
| Pensoft route | Read the JATS (the whole article, already supported) and merge Plazi's additions: treatment UUID, GBIF and CoL ids, classification, GBIF occurrences | The text is the same.  Plazi adds identities; SKOL adds the section-type mapping Plazi skips |
| Not in Plazi | Full SKOL pipeline; output is GG-XML ready to push | SKOL's reason to exist |

**Identity rule:** where Plazi has a treatment, its UUID is the
treatment's external identity.  SKOL's content-hash `_id` stays the
internal key.  This follows the audit rule "never let labels be the
only identity".

## 5. What the SKOL UI uses, against GG-XML

This is from an inventory of `django/search/views.py`, the result
widget and the React panels on 2026-12-14.

| UI field | In GG-XML? | Notes |
|---|---|---|
| Title (nomenclature text) | **Yes** | `subSubSection[@type='nomenclature']` |
| Description | **Yes** | `description`.  The search card shows description plus diagnosis; `diagnosis` exists, but Pensoft uploads leave it as raw headings (§2.3) |
| Source URL, DOI | **Yes** | `docSource`, `ID-DOI`, MODS |
| Plazi deep links | **Yes** | `httpUri`, treatment UUID.  This makes `bin/backfill_plazi_uuids.py` a by-product of the import |
| Journal page (`empirical_page_number`) | **Curated route only** | `pageNumber` per element.  Pensoft route: first page of the article only |
| PDF page (`pdf_page`) | **Curated route only** | `pageId` per element (0-based).  Pensoft route: always 0 |
| Paragraph and line number | Partly | Paragraph order can be derived; lines are not represented |
| Context-viewer spans (`start_char`, `end_char` into the `.ann` text) | **No** | Derived by rendering the document's text and recording offsets |
| `taxon_id` | No | SKOL content hash |
| Embeddings | No | SKOL-derived |
| Structured features (`json_annotated`, `json_canonical`), vocabulary tree | No | SKOL-derived.  GG `quantity` normalization is a partial overlap |
| Similarity | No | Computed per query |
| "View PDF" (`article.pdf` attachment, licence-checked) | No | SKOL ingest record |
| Sources page (journal, ISSN, publisher, counts, nomenclatural acts, sanctioning markers) | Partly | Journal and ISSN are in MODS or `ID-ISSN`.  Counts are SKOL aggregates.  **Sanctioning (": Fr.", ": Pers.") is fungus-specific and has no GG attribute** |
| `taxonomy` flag, `synthetic_nomenclature` | No | SKOL classifier outputs |

## 6. Metadata SKOL needs in addition to a GG-XML document

1. **Ingest record:**
   - source artifact and its digest;
   - PDF attachment and licence status;
   - `pdf_url` and source URL;
   - ingest DB and doc id;
   - resolved source name.
2. **Page alignment for Pensoft-route documents:** element → physical
   PDF page and printed page.  This is card j3tpuVq5's territory: the
   formatted form of each downloaded XML.
3. **Text rendering and offsets:** the rendered text with a reader
   version, and the spans into it that the context viewer uses.
4. **Provenance per assertion:** layer, model and version; confidence;
   the competing claims that lost.  This includes Plazi's own
   assertions, held as one origin among several.
5. **SKOL-derived products:** embeddings (key, model), structured
   JSON with its vocabulary version, the vocabulary tree.
6. **Classifier outputs:** `taxonomy`, `synthetic_nomenclature`,
   duplicate-detection results (§8.9).
7. **Labels finer than GG-XML's:** `habitat`, `host`, `substrate`
   (folded to `biology_ecology` on export).
8. **Mycology-specific nomenclature:**
   - sanctioning;
   - MycoBank and Index Fungorum registration numbers.  GG-XML from
     Pensoft keeps MycoBank only as a pass-through `named-content` or
     `ext-link`;
   - basionym links where the GG `status` does not express them.
9. **Plazi lookup state:** `plazi.uuids`, `looked_up_at`, the route
   (curated or Pensoft) and the approval facets present.
10. **Experiment membership:** which experiment produced which
    assertion.

## 7. Pushing to Plazi

- **Technical acceptance** is the Gatekeeper rules plus Plazi's
  processing specification (§2.1).  Both are mechanical checks SKOL
  can run before submitting.
- **Organizational acceptance is not technical.**  Pensoft deposits as
  an account (`checkinUser`).  An automated third-party depositor
  needs an agreement with Plazi: account, review policy, and whether
  SKOL's machine output counts as "approved" for each facet.  **This
  is a conversation with Plazi, not a design decision we can make.**
- **SKOL's finer section types** need either Plazi's agreement to new
  `subSubSection` types or folding on export (§2.3).
- **Where SKOL keeps what it would push (operator, 2026-12-14):**
  `skol_plazi_treatments_outbound`, the counterpart of GG-1's
  `skol_plazi_treatments_inbound`.

## 8. Effect on work in flight

- **E6-1b JATS reader:** since E6-1b-3 (reader version 3) it stores
  TaxPub's and JATS's own element names; its SKOL labels
  (`TaxonName`, `Institution-code` and so on) come through span
  label set v6 and map to GG names in the writer's table:
  - `TaxonName` → `taxonomicName`;
  - `Institution-code` and `Collection-code` → `collectionCode`.
    GG-XML does not separate the two; Darwin Core does.  We keep the
    separation and fold it on export.
- **Store integration (E6-1b, 3 cu):** unchanged.
- **§8.3 Biology split:** proceeds with SKOL's finer labels.  Its
  export folding to `biology_ecology` joins the mapping table.
- **New work, if accepted.**  Suggested estimates (Claude,
  2026-12-14); the points extension holds the user's estimate.
  - Fetch and cache Plazi GG-XML for corpus articles.  **3 cu.**
  - `gg_reader`: GG-XML treatment → document model, with tests on
    Pensoft-route and curated samples.  **5 cu.**
  - Label → GG mapping table and `gg_writer`, with the round-trip test
    of §3.3.  **13 cu**, split into five cards of 2–3 cu.
  - Gatekeeper and processing-spec checks as a SKOL validator.
    **5 cu.**
  - Short-circuit routing at ingest (§4).  **5 cu.**
  - Measure Plazi coverage of SKOL's corpus from the existing
    `plazi.uuids` stamps.  **1 cu.**

## 9. Open questions

1. ~~Store GG-XML itself, or the document model?~~  The document model
   (§3), accepted 2026-12-14.
2. How do we get whole-article GG-XML when Plazi has it?  `xml/<masterDocId>`
   returns 404.
3. Will Plazi accept automated deposits from SKOL, under what review
   policy, and will it take `habitat`/`host`/`substrate` section
   types?
4. On the curated route, does Plazi's GG-XML override SKOL's
   extraction, or is it one more origin that SKOL's resolution weighs?
   §4 proposes "authority layer, still checked".
5. ~~In GG-7's harvest, what does SKOL do with a figure that lists no
   licence of its own?~~  Approved with all Plazi figures, 2026-12-14
   (§2.4).  It mattered because a figure cited in a nomenclatural act
   can be part of a taxon's definition.
