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
