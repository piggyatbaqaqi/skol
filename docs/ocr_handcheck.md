# OCR hand check on scans: transcription conventions and rubric

Part of the OCR bake-off (Trello JnXFTlbK, E6-1a-2; this document is
E6-1a-2h1).  The hand check measures how well each OCR tool reads
**scanned** pages, where there is no TaxPub XML to score against.

## The set

`bin/ocr_bakeoff_scans.py` draws it (operator decisions, 2026-12-06):

* 30 scans: 5 from each of six groups (The Journal of Mycology,
  Persoonia vols 1–19, Cryptogamie Mycologie before 1995, Sydowia,
  Mycotaxon, and old mykoweb bulletins);
* 4 consecutive pages per scan, around text the v4 model labelled
  Nomenclature or Description.  Persoonia and Cryptogamie have no v4
  annotation, so their windows are aimed by taxonomic markers in the
  PDF's own text layer instead (new names, types, material examined,
  measurements, morphology terms; operator, 2026-12-06).  Each
  manifest entry's `window` says which: `annotation`, `text layer` or
  `random`;
* every page a page-sized image of at least 140 DPI.

The draw of 2026-12-06 (seed 20261206) has 20 windows aimed by
annotation and 10 by the text layer.  Its languages are English,
French (Cryptogamie, Revue de Mycologie, one Persoonia), German and
Latin (Sydowia; one 1912 window is almost all Latin), Latin
diagnoses elsewhere, and one Spanish article opening; no Dutch.
Two earlier draws are kept for the record: `scans30-draw1/` (25
scans, before Cryptogamie was ingested) and `scans30-draw2/` (random
windows for the unannotated groups).

The set lives in `/data/skol/ocr-bakeoff/scans30/`, outside git:

| Path | What |
|---|---|
| `manifest.json` | the bake-off manifest, with `group`, `dpi`, `source_pages` |
| `scans.json` | the draw: seed, candidates per group, every skip and its reason |
| `pdfs/<stem>.pdf` | the 4-page excerpt the tools read |
| `baseline/<stem>.txt` | today's `article.txt` for those pages |
| `pages/<stem>/page-NNN.png` | each page at 200 DPI, NNN the page in the original PDF |
| `refs/<stem>.md` | the reference transcription (below), as corrected |
| `refs/<stem>.claude.md` | Claude's transcription as written, frozen; the spot-check counts are measured against it |
| `grades/<stem>.json` | spot-check results and structure grades (below) |

## Who does what

1. **Claude transcribes** every page into `refs/<stem>.md`, following
   the conventions below, and the review tool freezes a copy as
   `refs/<stem>.claude.md`.
2. **The operator corrects the transcription** of one document per
   group, six documents in all, editing `refs/<stem>.md` in place.  The
   review tool counts the corrections; nobody counts by hand.
3. **Claude grades structure** for every tool, page by page, into
   `grades/<stem>.json`.  The operator checks the grades of the same
   six documents.
4. **`bin/ocr_bakeoff_handcheck.py`** (E6-1a-2h3) scores every tool
   against the corrected references and reads the grades.

## Transcription conventions

The reference records **what is printed**, not what the author meant.
Keep the original spelling, misprints, capitalisation and punctuation.
Don't correct the text or modernise it.

### Pages and lines

* Each page starts with a comment line naming its page in the original
  PDF:

  ```
  <!-- page 7 -->
  ```

* **One printed line per text line.**  The scorer counts dropped and
  invented lines, and the review page compares line by line.
* **Hyphens at line ends stay as printed** (`Pleo-` / `spora`).  The
  scorer joins hyphenated line ends the same way in the reference and
  in each tool's output.
* A blank line separates paragraphs and other blocks.
* **Two or more columns:** transcribe the left column top to bottom,
  then the right.  The same applies to a page laid out in blocks: follow
  the order a reader would.
* **A two-page spread** (one PDF page holding two printed pages) keeps
  its one page comment: the left page, then the right, each with its own
  running head (operator, 2026-12-06).
* **Italics across a line break** stay open: the run is opened where it
  starts and closed where it ends, as in ordinary Markdown (`*Hohen-` /
  `buehelia repanda*`).  A run interrupted by a page comment, a
  `{{head}}` or a `{{caption}}` line is closed before that line and
  reopened after it (operator, 2026-12-07; replaces close-and-reopen
  at every line).

### Characters

* **Diacritics exactly as printed:** é, ü, ø, ç, ñ.
* **Special characters as Unicode,** never typed as look-alikes:
  µ, ×, ± ° ½ ¼ ♂ ♀ † ‰ – —.
* **Substitutes stay; typeface forms don't** (operator, 2026-12-06).  Where the printer used
  a *different character* in place of the right one, write what is
  printed: the letter x for ×, a u (italic: `*u*`) for µ, ⇌ or = for ×,
  ´ for an apostrophe in a text that also prints ’, ■ for a missing
  letter.  Where the glyph is only *this typeface's form* of the right
  character, write the character: a slanted apostrophe as `'`, a φ-like
  ø as `ø`, ≪ ≫-like quotes as `« »`.  Damaged or broken type is read as
  the intended letter; genuine misprints are kept.
* **Spaces before punctuation** are written as they appear; old French
  and German print sets thin spaces before ; : ? and the scorer ignores
  whitespace before punctuation (operator, 2026-12-06).
* **A printed asterisk** is escaped, `\*`, so it can't read as emphasis
  (operator, 2026-12-06).
* **æ and œ stay as letters** (`Agaricaceæ`).  Typographic ligatures
  (fi, fl, ff, ffi) become plain letters.
* **Long s (ſ) is written as s.**
* **The old per-cent sign** (⁰/₀, a small 0 over a slash over a
  small 0) is written as `%` (operator, 2026-12-06).
* **Superscripts and subscripts:** the Unicode character where one
  exists (`µm³`, `CO₂`), otherwise `^{…}` and `_{…}` (`P_{H}`).  The
  scorer flattens both to plain text before comparing; the reference
  still records that the text was raised or lowered (operator,
  2026-12-06).
* **Capitals and small capitals** are written as capitals
  (`KRIEGLSTEINER`).
* **Text that can't be read:** `[?]` for each illegible word, and
  `[?word]` for a reading that is uncertain.

### Emphasis

* *Italics:* `*Inocybe borealis*`.
* **Bold:** `**Bold**`.
* **Letter-spaced emphasis (*Sperrsatz*)** is written as *italics*,
  with the letters closed up into words (`*Erysiphe heraclei* DC.` for
  `E r y s i p h e  h e r a c l e i DC.`).  Italics are how modern
  academic text renders that emphasis; bold is for text scanned for
  keywords or warnings, which this is not (operator, 2026-12-06,
  replacing the 2026-12-03 choice of bold).  So a reference does not
  tell Sperrsatz from italic type; the review page shows the page
  image when that matters.
* **A personal name in Sperrsatz is emphasised whole,** initials and
  given names included, with the comma between them inside the run:
  `*Akai, S.*`, `*Thirumalachar, M. J.* & *Narasimhan, M. J.*`,
  `Dr. *F. Petrak*`.  A lone initial can't show letter-spacing, so this
  follows the name, not the type (operator, 2026-12-07).

### Blocks

* **Display headings:** a section title set on its own line (centred,
  larger, bold or capitals) is a Markdown heading, `# Title`.  Use
  `##` only where the page plainly prints two levels.
* **Taxon and entry heads** set as their own paragraph in distinct type
  (centred, bold, small capitals) are headings too, `#` on every printed
  line of that paragraph, citation lines included.  Where the
  description follows with no blank line, only the head line(s) get
  `#`.  A heading printed over several lines has `# ` on each line
  (operator, 2026-12-06).
* **A journal masthead** on a title page, and each line of a running
  head printed over two lines, is a `{{head}}` line (operator, 2026-12-06).
* **Run-in headings stay inline,** without markup, as printed
  (`Diagnosis. Pileus 2–4 cm …`).
* **Tables** are Markdown pipe tables, one printed row per line, cells
  as printed.  Ruled lines are not transcribed.  A cell that wraps onto
  a second printed line is joined into its row; a table printed
  sideways is transcribed in its own reading orientation; a table's
  title ("Table I. …") is a `{{caption}}` line (operator, 2026-12-06).
* **Keys:** each lead on its own line, as printed: the couplet number,
  the text, and the destination (a number or a name).  No blank lines
  between leads (operator, 2026-12-06).
* **Dot leaders** are kept as a run of dots, where the page prints
  them, including one that starts its own line; spaced leaders
  (`. . . .`) as printed.  The number of dots need not match the page
  (operator, 2026-12-07; replaces "dot leaders become a single space").
* **Line prefixes** mark text that isn't body text.  The scorer uses
  them to keep this text apart from the body:

  | Prefix | For |
  |---|---|
  | `{{head}} ` | running head |
  | `{{folio}} ` | page number |
  | `{{foot}} ` | running foot (journal line, printer's signature) |
  | `{{note}} ` | footnote (first line; continuation lines get it too) |
  | `{{caption}} ` | figure or plate caption (each line) |
  | `{{extra}} ` | printed or stamped text that isn't part of the work: library stamps, handwriting, a scanner's target strip |

  The scorer ignores `{{extra}}` lines in both directions: reading
  them is no error, and neither is missing them.
* **A running head and folio printed on one line** stay one line,
  under `{{head}}` (`{{head}} Neue Literatur. 107`); one printed line
  is one text line (operator, 2026-12-06).
* **Hanging-indent entries** (reference lists, literature reviews,
  lists of specimens): each entry is a block, with a blank line between
  entries; line breaks inside an entry are as printed (operator,
  2026-12-06).
* **Horizontal rules and ornaments** are not transcribed, anywhere on
  the page (operator, 2026-12-08).
* **Figures and plates:** the picture itself and any labels inside it
  are not transcribed.  Its caption is.  A caption printed beside text
  that wraps around the figure goes after the paragraph it interrupts;
  a section of plate legends ("Légende des planches") is all
  `{{caption}}` (operator, 2026-12-06).
* **A page with no text** (a plate with no caption) holds only its page
  comment.

## Spot-check rubric (operator)

**Which documents:** one per group, chosen at random by the review
index (E6-1a-2h2), six documents and 24 pages in all.

**The operator's step: correct the transcription.**  Go through each
page of `refs/<stem>.md` line by line against the page image, and edit
the file:

* fix a wrong line: any wrong character, wrong markup (emphasis,
  heading, prefix) or wrong order;
* add a missing line where it belongs;
* delete an invented line.

Nothing else to record.  The review tool (E6-1a-2h2) compares
`refs/<stem>.md` with the frozen `refs/<stem>.claude.md` and writes the
`spotcheck` section of `grades/<stem>.json` (format below): the lines
Claude wrote, and how many were changed, added and deleted.  The
comparison is also the record of exactly what was corrected.

**Accepting the references:** the corrections (changed + added +
deleted lines) as a share of the lines Claude wrote, over all six
documents, decide (operator, 2026-12-06):

* **At most 1 %:** accept every reference.
* **More than 1 %, up to 3 %:** Claude re-checks every reference in the
  groups where errors were found, and the operator corrects one more
  document from each of those groups.
* **More than 3 %:** Claude transcribes those groups again, and the
  spot-check repeats for them.

A reference is only useful if it is much better than the tools it
judges.  On the 2026-11-30 smoke scan, the best image-reading tool
(olmOCR) read *foetens* correctly 15 times where the old text layer had
22, so the tools' errors are far above 1 % of lines.

## Structure rubric

Each tool gets a grade for each page and item: **2**, **1**, **0**, or
**n/a** when the page has no such thing.  Claude grades every page; the
operator checks the grades of the six spot-checked documents.

| Item | 2 | 1 | 0 |
|---|---|---|---|
| **headings** | every display heading marked as a heading, and nothing else | some marked, or body lines marked as headings | none marked, or headings run into the body text |
| **apparatus**: running heads, folios, footnotes | kept out of the body, or on lines of their own at the page's start or end | on their own lines, but in the middle of the body | run into a body sentence |
| **captions** | each caption a block of its own | present, but merged with another caption or split apart | run into a body paragraph, or missing |
| **tables** | rows and columns kept, cells right | cells in reading order without structure, or structure with misplaced cells | cells missing or scrambled |
| **keys** | each lead on its own line, with its number and destination | leads present, but run together or missing destinations | scrambled or missing |
| **emphasis**: italics and Sperrsatz | most of it marked | some of it marked | none marked |
| **spaced words**: Sperrsatz | letter-spaced words rebuilt as words | some rebuilt | left as spaced letters, or run together with their neighbours |
| **reading order** | as printed, columns included | one block out of place | columns interleaved line by line, or several blocks out of place |

## `grades/<stem>.json`

```json
{
 "stem": "scan_sydowia_v22_1968_2648489c",
 "spotcheck": {
  "checker": "operator",
  "lines": 212,
  "changed": 2,
  "added": 0,
  "deleted": 1
 },
 "structure": {
  "grader": "claude",
  "tools": {
   "docling": {
    "7": {"headings": 2, "apparatus": 1, "captions": "n/a",
          "tables": "n/a", "keys": "n/a", "emphasis": 0,
          "spaced_words": 0, "reading_order": 2}
   }
  }
 }
}
```

`spotcheck` is present only for the six checked documents, and the
review tool writes it; don't edit it by hand.  The structure grades are keyed by tool, then by page in the original PDF,
then by item.  The operator's corrections replace Claude's grades in
place; the file keeps no history, and git doesn't track it.

## Automatic measures

`bin/ocr_bakeoff_handcheck.py` (E6-1a-2h3) compares each tool's text
with the references.  Before comparing, it removes the markup
(`***bold italic***` included, and the `\*` escape), flattens
superscripts and subscripts, reduces any run of three or more dots
(spaced or not) to one leader mark, ignores whitespace before punctuation,
closes up hyphenated line ends and sets the prefixed lines aside.
The printed substitutes for × and µ (x, ⇌; u) count as the
character they stand for (operator, 2026-12-06); `=` does not, since
mapping it would break real equals signs (operator, 2026-12-08).
Hyphens at line ends are closed up on both sides, true compounds
included, so a tool is marked down only for keeping such a hyphen
mid-line.  An output line at least 80 % similar to one of the
reference's apparatus blocks, or contained in one, is set aside with
it: tools join a caption's lines and split a head from its folio
(operator, 2026-12-08).  It measures:

* character and word error rates of the body text;
* Latin names read exactly: the names come from the references via
  local gnfinder;
* special characters kept (µ × ± ° and diacritics);
* lines dropped, and lines invented (text that matches no reference
  line: the fluent substitutions vision models make): a line counts
  when under half its words align with the other text, and an output
  line of fewer than three words never counts as invented (operator,
  2026-12-08);
* the structure grades above, averaged per item.

Wherever emphasis is compared, it is compared word by word, and a
token that is only initials (`S.`, `Th.`, `J. P.`) is ignored in both
reference and output: no tool can see that an initial belongs to a
letter-spaced name (operator, 2026-12-07).

Beside them, unscored: each tool's figure count (`figure_count` in
`bin/ocr_bakeoff_figures.py`; none for a tool that can't extract
figures) next to the number of captioned figures in the reference, to
catch a plate page cropped to nothing or a grid of photographs saved as
one image.  Figures themselves are not graded: the references hold no
figure ground truth, captions are already scored, and figure cropping
doesn't depend on which tool reads the text (operator, 2026-12-07).

Results are reported per group and pooled, so a tool that fails on one
era or language shows up.
