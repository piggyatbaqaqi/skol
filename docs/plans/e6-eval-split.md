# E6-eval: splitting documents into test, development and training

Status: proposed 2026-12-14.  Card: E6-eval-1 (Trello Em2xTM4Q).
Parent: E6-eval (Trello 8LzYoSu6).
Related: [jats-reader.md](jats-reader.md) §4 decision 9 (OCR of JATS
documents), E6-6b (document dedup, Trello 5ptxG6OR).

## 1. What was decided (operator, 2026-12-14)

* Every JATS document whose PDF is recovered gets OCRed, and the
  pairs (JATS reading, OCR reading) are divided into test,
  development and training sets **from the start**.
* The split is a function of the **DOI**, not the ingest id, so two
  ingest documents of the same article land in the same split.
* Pensoft TaxPub and PMC are split now, by the same function.  A
  document's split is fixed when it is assigned; the PMC PDF backfill
  adds members to each split without moving any.
* The structure store keeps one record per reading, with ids that are
  worked out from the ingest id; pair-level facts live in an
  evaluation record outside the store (§4).

## 2. Why the DOI, and why now

**DOI.** MycoKeys is in both the Pensoft ingest and PMC (1,075 PMC
documents).  Splitting on the ingest id could put one copy of an
article in test and the other in training, which leaks the test set
into training.  The DOI names the work.

**Now.** Membership is decided before anyone reads a result, so no
choice about the test set can be influenced by results.  It is a pure
function, so assigning early costs nothing and never changes.

## 3. The split function

```
split(doi) -> 'test' | 'dev' | 'train'

key    = normalize(doi)
bucket = int(sha256(SALT + '\0' + key).hexdigest(), 16) % 100
'test'  if bucket < 15
'dev'   if bucket < 25
'train' otherwise
```

* **Version.**  `SPLIT_VERSION = 'split-1'` names the salt, the
  normalization and the thresholds together.  Changing any of them is
  a new version; a document is never quietly reassigned.
* **Normalization.**  Strip whitespace; strip a leading
  `https://doi.org/`, `http://dx.doi.org/` (either scheme or host) or
  `doi:`; percent-decode; lowercase (DOIs are case-insensitive).  The
  normalizer's tests should use DOIs drawn from `skol_dev`, including
  SICI-style DOIs with `<`, `>` and `;`.
* **Salt.**  A fixed string, so the split cannot line up with
  `structure_ocr.shard_of`, which hashes the ingest id with no salt.
* **Fractions.**  15% test, 10% development, 75% training.  At 95%
  confidence a document-level proportion reaches about ±2% at roughly
  2,400 test documents; 15% of the ~14,000 JATS documents with a DOI
  is about 2,100 before PDF recovery losses, so the headline numbers
  will be somewhat wider than that until other sources join.
* **No DOI: never test.**  A document without a DOI can't be checked
  for duplicates, so it goes to `train`.  Today that is 11 PMC
  documents.  (Scanned literature without DOIs will need its own key,
  such as a BHL item id; that is outside this note.)

## 4. Where the split is recorded

The function is authoritative.  The evaluation record keeps a copy for
queries and audits:

| Field | Meaning |
|---|---|
| `_id` | the normalized DOI |
| `split`, `split_version` | the function's answer, and which function |
| `ingest_ids` | every ingest document with this DOI |
| `alignment`, `aligner_version` | how well the PDF matches the XML (later card) |

Nothing that the structure store already says (whether there is a PDF,
OCR output or a JATS reading) is copied here.  A check recomputes
`split` for every record and fails on any disagreement.

The evaluation record needs the second reading per document and the
alignment check, which come later.  **The split function doesn't**:
it can be implemented, tested and reported on now.

## 5. Caveat: PDF recovery isn't random

Some publishers will refuse automated PDF downloads, so the usable
test set (assigned to test, has a PDF, passes alignment) will lean
toward journals whose PDFs come through.  Training leans the same way,
so the split stays fair, but headline numbers overrepresent those
journals.  Report per journal, and report what share of each journal's
test DOIs reached a usable pair.

## 6. Duplicates across splits (accepted 2026-12-14)

The DOI keeps together every copy of an article that carries the same
DOI.  Two kinds of copy escape it:

* **A copy without a DOI.**  The first report on skol_dev found 921
  documents without a DOI whose exact title matches a document with
  one.  All 921 go to training; their twins are 105 test, 98
  development and 638 training, so about 1.6% of test also appeared in
  training.  By journal: Mycotaxon 542, Persoonia 251 (under both
  journal names), Fungal Systematics and Evolution 65, no journal 21.
* **One work with two DOIs**: a preprint and its published version, or
  a Zenodo deposit and the article.

**Rule: drop from training, never move test.**  `split-1` stays a
pure function of the DOI.  When a training or development set is
built, any document that duplicate detection links to a document in a
more protected split is dropped from it (test over development over
training).  Test membership never moves and test never shrinks; the
cost is a little training data.

Linking is E6-6b's job (document dedup, Trello 5ptxG6OR), and so is
checking the rule: its tests and report show every document linked to
one in a more protected split, and that it was dropped.  A title-only
count in `bin/eval_split_report.py` was considered and dropped
(operator, 2026-12-16): a title alone can't tell a duplicate from a
recurring heading (on skol_dev, 1,394 of 1,599 exact-title matches sit
in groups larger than three, such as "Editorial Board"), making it
trustworthy means doing E6-6b's matching, and no training set is built
from the split before E6-6b lands.  The leak's size is recorded above.

## 7. Open questions

1. ~~Where the evaluation records live: a new CouchDB database, or a
   file under version control?~~  **Decided (operator, 2026-12-16): a
   new CouchDB database**, as the golden sets are (`skol_golden_v2`,
   `skol_golden_ann_*`; docs/couchdbs.md).  It is named and added to
   docs/couchdbs.md by the card that first writes it.  The check in
   §4 (recompute `split` for every record) stands in for the review a
   diffable file would have given.
2. ~~Whether development needs to be split further by source (Pensoft
   apart from PMC) for treatment-level work, given TaxPub is the only
   source with treatment markup.~~  **Decided (operator, 2026-12-16):
   no further split.**  Every source already goes through the same
   function, so a source's share of development or test is a filter;
   report per source.  Treatment-level numbers come only from the
   TaxPub documents with a PDF (about 900, so roughly 135 in test),
   and at 95% confidence they are about ±8%, against about ±2% for
   document-level numbers.  Report them with that width.
3. **Held-out documents for the layer measurements built on the hand
   set** (raised 2026-12-19).  None of the 190 hand-v2 documents has a
   DOI in skol_dev, so all 190 fall in training, and the split holds out
   none of the data that the layout filter (E6-2) and the block labeler
   (E6-4) are measured on.  The TaxPub test documents can score labels
   that TaxPub states (front, body and back; `sec-type`), but not hand
   tags such as `Page-header` or `Key`.  Options:
   (a) hold out the 30 gold documents (`is_golden` in
   `skol_training_v2`, carried as `golden` in the label store) as the
   hand set's test set;
   (b) give documents without a DOI a split from another stable key,
   such as the ingest id.  That changes the "no DOI: never test" rule
   of §3, gives up the duplicate check that rule protects, and needs a
   new `SPLIT_VERSION`;
   (c) cross-validate within the hand set, with folds by journal volume
   so that one volume's running heads don't appear in both training and
   test.
   (d) give the hand set its real DOIs.  164 of the 190 (all Mycotaxon)
   print their DOI on the first page, and the operator found DOIs for
   all six DOI-less documents in a sample (2026-12-19).  The DOI cards
   (DOI-1 to DOI-4 on the ingestors list: https://trello.com/c/DiuxRliu,
   https://trello.com/c/4M5hoYRI, https://trello.com/c/pUj6uGvB,
   https://trello.com/c/kcxW9mmw) would do this.  The split rule is
   unchanged, but documents move from training into test and
   development, so the version changes all the same.
   Suggested: (a) for reported numbers, with (c) for model selection.
   With (d), the hand set's own test share replaces (a).
   Thirty documents are thousands of blocks, but blocks in one document
   aren't independent, so the confidence intervals should be computed
   over documents (a bootstrap over documents, say), not over blocks.
   The golden 30 are not clean held-out data for rules already tuned on
   the hand set: see §8.

## 8. Measuring rules tuned on the hand set (raised 2026-12-22)

**Status: deferred.**  The operator is still correcting the hand files
label by label; this plan runs after that editing stops, so that the
measured documents and labels hold still.

### 8.1 Why the current numbers are development numbers

The E6-2c caption rules (R1–R9 in `ingestors/caption_text.py`) and the
retag rules (`ingestors/hand_retag.py`) were written from miss lists
drawn from all 190 hand documents, golden ones included.  The golden
flag keeps the 30 out of model training (`skol_training_v2_no_golden`),
not out of rule writing.  Three biases push the reported agreement up:

1. **Only disagreements were reviewed.**  Each hand pass looked at spans
   where the hand label and the rules differ.  A span where both are
   wrong never comes up, so agreement can only rise.  This applies to
   every label the operator corrects this way, not only Figure-caption.
2. **Some rules come from one or two examples** (R5 legend stubs, R6
   plate number then panel line).  Typographic rules ("Fig. 3.",
   "Bar = 10 µm", legend headings) should transfer; those may not.
3. **Few independent documents.**  The olmOCR caption scores rest on 18
   documents with captions; the three largest (fac60f, 76200f, 585cd8)
   hold 32% of hand captions.

Snapshot (2026-12-21, report
`data/experiment6/layout_agreement/hand-v2_2026-12-21_e6-2c-hand-pass.json`,
caption text included; intervals from a bootstrap over documents):

| Engine, set | Docs | Recall (95% CI) | Precision (95% CI) |
|---|---|---|---|
| olmOCR golden | 4 | 0.985 (0.93–1.00) | 0.995 (0.99–1.00) |
| olmOCR other | 14 | 0.965 (0.94–0.99) | 0.991 (0.97–1.00) |
| Docling golden | 26 | 0.922 (0.85–0.98) | 0.947 (0.88–1.00) |
| Docling other | 146 | 0.954 (0.93–0.97) | 0.974 (0.96–0.99) |

The golden documents score no higher than the rest, which argues
against gross overfitting, but they were tuned on and are not a test.
Report E6-2c numbers as "on the development set the rules were tuned
on" until §8.2 is done.

### 8.2 The measurement

1. **Freeze.**  Record the commit of the rule tables (caption and
   retag) and the hand-file commit in `~/lab/skol`.  No rule changes
   between here and step 5.
2. **Agreement audit (bias 1).**  Draw a random sample of about 100
   spans per audited label where the hand label and the rules *agree*,
   stratified by document, and review them blind to the rule output.
   The error rate found estimates how much the reported agreement
   overstates the truth.
3. **Precision outside the 190.**  Review a random sample of about 200
   blocks the frozen rules call captions, from documents not in the hand
   set, spread over at least 25 documents.
4. **Recall outside the 190.**  Label captions only, blind to the rules,
   in about 25 olmOCR documents not in the hand set, chosen by journal
   volume so no volume in the 190 dominates.  Expected interval about
   ±3–5% at 95%.  These documents become the hand set's test share and
   are never used to write rules; with option (d) of §7 item 3, take
   them from the DOI split's test share instead.
5. **Score** with `bin/layout_agreement_report.py`, intervals over
   documents, and commit the report beside the development one.

Steps 2–4 are hand work; their sizes follow the 95%-confidence rule for
audits.  Cross-validation by journal volume (§7 item 3 (c)) remains the
tool for choosing among rules, never for the reported number.
