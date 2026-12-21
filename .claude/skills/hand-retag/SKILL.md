---
name: hand-retag
description: Change labels in the hand-v2 YEDDA files (~/lab/skol/skol_ann_merged_processed) by rule, have the operator review the changes, and carry them into the label store and the agreement report. Use when the operator settles a labelling convention ("legend headings are captions"), asks to retag a kind of span across the hand files, asks to split figure text off captions, proposes a new label, or asks to import hand edits or rerun the agreement report after them.
---

# Hand retag

A labelling convention is the operator's decision. Your job is to turn it
into a rule, show exactly what it changes, and carry the result through to the
report. Steps 3, 6 and 7 change shared data: each needs the operator's
approval, and an approval covers one run.

Commands assume the repo root and the `skol3.14` environment
(`conda run -n skol3.14 --no-capture-output python ...`). `$S` is your
session's scratchpad.

## 1. Choose the route

| The change | Do this |
|---|---|
| One or two spans | Give the operator an edit list: training id, line, old label, new label, and the text. They edit. |
| A kind of span recognisable from its own text | A rule for `bin/retag_hand_spans.py`, below. |
| Figure text at the top of a caption span | `bin/mark_figure_text.py`, which splits spans. It has the same `--review` and `--write`; go to step 3. |
| Anything that depends on neighbouring spans or position | Neither tool can do it. Say so, and discuss the design first. |

If the convention is new, count how the hand files label such spans today
before writing the rule. The counts show the operator what the decision costs
and give you the number of spans to expect in step 3.

If the label isn't in `skol_classifier/label_sets/hand-v2.json`, go through the
gate below first. Otherwise go to step 2.

### The gate for a new label

**Never add a label without asking the operator an explicit question about that
label, by name, and getting a yes.** These are not a yes: approval of a rule,
its tests or a retag; an operator's remark that something might deserve its own
label; an unknown label already in a hand file, which is usually a typo. Don't
edit the label set, or a test that pins it, to make something else pass.

Ask in a message of its own, not as one item in a list of approvals. Give:

- the exact spelling, and a definition that says what is out as well as in;
- the closest existing label, and why it won't do;
- how many spans in how many documents would get it, with a few examples;
- its place in each projection: is it a layout label, a treatment label or
  both, and what it folds into where it isn't a member;
- whether to amend hand-v2 in place or start a new version. In place is only
  for a label that leaves the meaning of every existing one alone. It changes
  the label-set digest, so a model trained on the old set is refused at load;
  say whether any exists. Stored records whose hand file doesn't change keep
  the old digest.

After the yes, by TDD: `skol_classifier/label_set_test.py` and the other tests
that pin the tags, then the JSON file, including its description, with who
decided and when. Commit that on its own, before any rule that uses the label.
Then carry on with step 2: the rest is the same as for any retag. Figure-text
(806bb1b, 79a5133) is the worked example, except that there the label and its
pass share commits.

## 2. Add the rule

Skip this if `python bin/retag_hand_spans.py --help` already lists it.

- A rule is one row of `RULES` in `ingestors/hand_retag.py`: name,
  description, `matches`, `target`, and optionally `sources`, the only labels
  it may replace. The first rule that applies to a span decides its label, so
  order matters when two can match the same text.
- Keep words in tables, not in regular expressions: citation openings in
  `ingestors/hand_retag.py`, caption and legend words in
  `ingestors/caption_text.py`. Add a word only when a hand file has an example
  of it, and that includes words in other languages.
- `caption_text.py` also drives caption detection and the Figure-text split. A
  change there needs their tests rerun and a `bin/mark_figure_text.py` dry
  run.
- TDD, as in CLAUDE.md: tests with real openings from the hand files, and near
  misses that must not match; the operator approves them; commit them as
  strict xfails; then implement.

## 3. Dry run, review, write

Check that nobody else is writing the hand files: another session (`ps`, the
card's comments) or the operator, who may have them open in an editor.

```bash
python bin/retag_hand_spans.py --rule NAME --review "$S/NAME.tsv"
```

Read the whole TSV yourself first. Compare the count with step 1 and explain
any difference. Then give the operator the counts by old label, the rows you
doubt, and the TSV's full path, and ask before writing.

```bash
python bin/retag_hand_spans.py --rule NAME --write
python bin/retag_hand_spans.py --rule NAME      # must report 0 spans
```

Without `--rule`, every rule runs. Name the rule, so that the write is the one
the operator reviewed.

## 4. Check the diff

```bash
git -C ~/lab/skol diff --stat -- skol_ann_merged_processed
```

The operator's own uncommitted edits show up here too, so the totals can be
larger than the tool's. `~/lab/skol` is the operator's repository: never commit,
restore or stash there. Remind them that the changes are uncommitted.

## 5. Check the labels

```bash
python bin/import_hand_labels.py --check-labels
```

This takes seconds and touches no database. `unknown` must be empty; an unknown
label stops the import. Report each one with its line for the operator to fix.

## 6. Import, when the operator says so

The operator often has more edits to make and defers this. Until it runs, the
label store and every report from it are out of date; say so.

`--replace` overwrites the stored labels of every document whose hand file or
structure record changed since the last import. Records edited in the store
itself are not overwritten: the document is listed under `conflicts`, and the
operator decides which version is right.

The import takes up to about 25 minutes, so run it in the background. Comment
on the Trello card when it starts. Local CouchDB only: production is the
operator's.

```bash
set -a; . ~/.skol_env; set +a
case "$COUCHDB_URL" in *localhost*|*127.0.0.1*) ;; *) echo 'not local'; exit 1;; esac
python bin/import_hand_labels.py --write --replace \
    > "$S/import.json" 2> "$S/import.err" \
  && python bin/layout_agreement_report.py \
    > "$S/report.json" 2> "$S/report.err"
```

Never print the CouchDB URL, user or password. In `import.json`, `replaced`
should equal the number of hand files changed since the last import, unless
documents were re-OCRed too. `missing` and `conflicts` should be empty.

## 7. Compare and commit the report

Compare `$S/report.json` with the newest report in
`data/experiment6/layout_agreement/`:

- `routes.<engine>.scores` holds the engine's own roles;
  `routes.<engine>.with_caption_text` adds the caption rules. Compare like
  with like. olmOCR has no caption role, so its `scores` recall for
  Figure-caption is always 0.
- Give hand counts, precision and recall, before and after, for each label
  that moved. If the caption rules also changed since the last report, say
  that the difference mixes the two causes.
- `stale` and `missing` should be empty.

Commit it by path as `hand-v2_<date>_<what changed>.json`, without overwriting
an earlier report.

## 8. Record the convention

Comment on the card the work belongs to: the convention and who decided it, the
rule's name, spans retagged by old label, spans left for hand editing, whether
the import has run, and the commits. In your reply, state the disposition of
every finding, including what you left out and why.
