# Approved content licences

`data/approved_licenses.json` is the machine-readable list of content
licences SKOL may ingest; `ingestors/licenses.py` reads it (through
`skol_share`, so it ships in the deb's `share/`).  This page records the
rule behind it.

## The rule (operator, 2026-11-23)

SKOL is a non-commercial, permanently free-access GPL-3.0 project
(`docs/structure_ocr.md` §1).  For content:

| Licence | Approved | Why |
|---|---|---|
| Public domain (BHL `NOT_IN_COPYRIGHT`, BHL "Not in copyright. The BHL knows of no copyright restrictions on this item.", Public Domain Mark) | yes | no restriction ("Not in copyright": operator, 2026-12-12) |
| CC0 | yes | no restriction |
| CC BY, CC BY-SA (any version) | yes | open |
| CC BY-NC, CC BY-NC-SA (any version) | yes | SKOL is non-commercial |
| CC BY-ND, CC BY-NC-ND (any version) | **no** | SKOL derives text (extraction, JSON) |
| CDLA-Permissive-2.0 | yes | permissive data licence (operator, 2026-11-27) |
| Elsevier open-access user licence | **no** | "may not redistribute, display or adapt" — stricter than ND (operator, 2026-12-12) |
| "No known copyright restrictions (as determined by scanning institution)" | yes | a positive statement of the scanning institution's due diligence; see *Takedown* (operator, 2026-12-12; rejected until then) |
| Blank, "Not specified", "Other" | **no** | not positive evidence, although BHL counts them as public domain |
| Anything unrecognised | **no** | recorded on the document so it can be added |

"Any version" includes jurisdiction ports: `creativecommons.org/licenses/by-nc-nd/3.0/fr/`
is `CC-BY-NC-ND-3.0-FR` and has the verdict of CC BY-NC-ND.

**Public domain by date** (operator, 2026-11-23): a work *published*
before the current year minus 95 (the US term for published works) is
approved as `public-domain-by-date` when its stated rights are blank,
"Not specified"/"Other", or not
recognised.  ("No known copyright restrictions" was on that list until
it was approved, 2026-12-12; it now keeps its own id at any date.)  A
positive licence (e.g. CC BY-ND) or an explicit
in-copyright statement keeps its own verdict.  The year is a volume's
latest year (BHL `EndYear`, else `Year`) or an article's own date.
Author death dates are not looked up, so unpublished works get no
date rule beyond this.  The number lives in `approved_licenses.json`
(`public_domain_by_date.years`).

Share-alike licences bind what SKOL publishes from those texts to the
same licence.

**Operator assertions** (2026-11-24): a source may carry
`license_assertion: {id, basis, decided_by}` for works whose rights
statement establishes nothing but whose status the operator has
decided, e.g. a US government work (17 U.S.C. 105) that BHL marks "Not
provided".  The `id` must be an approved licence; the assertion is
applied only to unestablished verdicts (blank, "Not specified",
"Other", unrecognised), never over a
positive licence or an in-copyright statement, and each document it
decides records it (`license_assertion`).  Current assertions:

| Source | Licence | Basis |
|---|---|---|
| `phaeocollybia-norvell-bhl` | public-domain | US government work (BLM Salem District, 17 U.S.C. 105) |

## Rightsholder permissions

A rightsholder may grant SKOL permission beyond its published
licence.  Each grant is recorded here, with the evidence filed under
`docs/permissions/`.

| Publisher | Published licence | Permission | Granted by | Date |
|---|---|---|---|---|
| Ascomycete.org (https://ascomycete.org) | CC BY-NC-ND 3.0 FR (grant covers every version and port of CC BY-NC-ND: operator, 2026-12-18) | Use of its published articles, given in reply to SKOL's request to extract taxonomic treatments for synoptickeyof.life: "I have no objection for using our published articles." | Nicolas Van Vooren, technical director | 2026-12-15 |

What the Ascomycete.org grant covers:

- **The request named:** extracting treatments from ascomycete.org
  articles and indexing them with the rest of the literature, for a
  non-commercial, open-access site that shows treatments locally and
  links back to the publisher.  The reply grants the use of the
  articles without narrowing that, so extraction (the derivative the
  No Derivatives term would otherwise forbid) is permitted.
- **The rest of the licence still binds:** non-commercial use and
  attribution, as for any CC BY-NC article.

**How a grant is applied** (Trello 703uNmmA): each grant is an entry
in `permissions` in `approved_licenses.json`, with `id`, `source` (the
`SOURCES` key in `ingestors/publications.py`), `licenses`, `granted_by`,
`date`, `scope` and `evidence` (its file under `docs/permissions/`).
`licenses` holds fnmatch patterns over licence ids, matched
case-sensitively: Ascomycete.org's is `CC-BY-NC-ND-*`.

- **Not `license_assertion`:** an assertion never overrides a positive
  licence such as CC BY-NC-ND; a grant applies to that source only.
- **The verdict stays honest:** `LicensePolicy.evaluate` and
  `is_approved` ignore grants, so CC BY-NC-ND is still rejected.  An
  ingestor asks `LicensePolicy.permission(source, license_id)` for a
  rejected licence, ingests the document if a grant applies, and
  records both: the published licence (`license_id`, `license_raw`) and
  the grant.

## Takedown (operator, 2026-12-12)

SKOL is scientific and non-profit.  Approving "No known copyright
restrictions" accepts the small risk that a rightsholder appears.  If
one does, SKOL complies with a takedown request for the *articles*
themselves (the stored PDFs and their text), but not for the
treatments extracted from them.

## Illustrations (operator, 2026-12-14)

- **In documents SKOL ingests itself:** those documents are public
  domain or under an approved open licence, so SKOL may reuse their
  illustrations with a citation.  The document's licence binds them
  as it binds the text: share-alike carries over, and a non-commercial
  licence keeps them non-commercial.
- **From Plazi:** approved.  Plazi holds that most illustrations in
  taxonomic works are not copyrightable (Egloff et al.,
  https://riojournal.com/article/12502/), and SKOL relies on that, as
  it does for treatment text (`docs/plans/gg-xml-target.md` §2.4,
  GG-7).  An illustration that carries a licence of its own is
  still recorded with that licence.

## Static sources follow the policy

A static source (`'static': True`, swept by `bin/ingest --static`) is
done under the registry entry *and* the licence policy it ran under,
so a change to `approved_licenses.json` makes every static source
pending again: approving a licence retries the volumes it had
rejected.

## Components (software and models)

The component rule is separate and stricter: software and models must
be OSI-approved, and non-commercial model licences are rejected
(`docs/plans/production-v5-execution.md`, "Model candidates are
licence-constrained", 2026-09-14).  `data/approved_component_licenses.json`
records the rule and the operator's decisions under it.  Nothing reads
it at run time, so it is not shipped in the deb.

| Licence | Verdict | Decision | For |
|---|---|---|---|
| CDLA-Permissive-2.0 | approved (exception) | operator, 2026-11-27 | Docling TableFormer weights; a permissive data licence, which OSI does not review |
| Modified AI Pubs OpenRAIL-M (`LicenseRef-AI-Pubs-OpenRAIL-M-modified`) | rejected | operator, 2026-11-27 | Marker, Surya and Indra weights: use restrictions, free only below $5M funding or revenue |

The OCR bake-off's audit of each component's code and weights is on
Trello JnXFTlbK (2026-11-27).

## Identity

Each licence has a stable id: its SPDX identifier where one exists
(`CC0-1.0`, `CC-BY-NC-SA-4.0`, ...), otherwise a fixed id
(`public-domain`, `no-known-copyright`, `unspecified`).  Documents store
the id (`license_id`) and the raw statement (`license_raw`); raw
statements are matched, never used as keys.  Creative Commons ids are
derived from the licence URL's family and version, so every version is
covered without listing it.

## Enforcement

Only the BHL ingestor (`ingestors/bhl.py`) enforces the list so far.
Only approved content may be *processed*; storing a complete
mixed-licence volume locally is accepted (operator, 2026-11-23).  So
for a volume whose articles have mixed rights:

* `article.pdf`, the attachment every pipeline step and the web site
  read, keeps a page only if every article touching it is approved
  (pages outside any article follow the volume's rights); other pages
  are blank pages of the same size, so PDF page numbers still line up.
* The complete download is kept outside CouchDB, at its mirror path
  under `/data/skol/www` (`SKOL_WWW_DIR`; `ingestors/web_mirror.py`),
  and recorded as `complete_volume` (`path`, `sha256`, `bytes`).  It
  must not be stored as a CouchDB attachment: `PDFAttachmentView`
  serves any attachment by name to anyone.
* Articles are located by `pdf_page_ranges` (runs of PDF pages; an
  article's plates are often bound elsewhere in the volume).
