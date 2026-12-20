# Running more than one development thread

Advice for the operator when two or more Claude sessions work on SKOL at
the same time (for example, one on layout and caption work, one on
ingestion).  The rules every session follows are in `CLAUDE.md`; this
page is about how to set the threads up so those rules rarely bite.

## Give each thread its own territory

- **One Trello card, or one list, per thread.**  Name it in the first
  message ("you are working on E6-2c", "you are working on the
  ingestors list").  The card's comments are the shared log: a session
  says there what it started, what it is waiting on, and what it left
  running, so the other thread (and a successor session) can see it.
- **Say which shared data each thread owns.**  The things outside git
  that two threads can damage are:

  | Resource | What a clash looks like |
  |---|---|
  | Local CouchDB databases (`skol_label_store`, `skol_dev`, the structure stores, `skol_training*`) | Two writers on one database; a `--replace` import racing a re-ingest of the same documents |
  | Hand files, `~/lab/skol/skol_ann_merged_processed` (its own git repo) | A tool rewriting files while you are editing them |
  | GPU (one 24 GiB card) | Two OCR or training jobs; one runs out of memory |
  | Redis (Docker, 127.0.0.1:6380) | Two rebuilds of the same keys |
  | `/opt/skol/models`, `/var/log/skol` | A model replaced under a running job |

  Telling a thread "the label store and hand files belong to the layout
  thread; don't write them" is cheaper than finding out afterwards.
- **Keep the threads on different files where you can.**  Two threads
  in one module will each see the other's uncommitted changes, and by
  the `CLAUDE.md` rules each will stop and ask you.

## Consider a worktree per thread

All sessions in one checkout share one working tree, so each sees the
other's half-finished edits: `git status` is noisy, tests can fail on
someone else's work in progress, and a careless commit can sweep up
another thread's files.  A separate worktree avoids all three:

```sh
cd ~/src/github.com/piggyatbaqaqi/skol
git worktree add ../skol-ingest -b ingest   # a checkout of its own, on a branch
# start the ingestion thread in ../skol-ingest
# ...later, from the main checkout:
git merge ingest
git worktree remove ../skol-ingest
```

The cost is merging the branch back, and remembering that the worktree
shares the conda environments, CouchDB, the GPU and every other
resource in the table above; only the files are separate.  For short or
clearly separate pieces of work one checkout is fine; for a thread that
will run for days, a worktree is worth it.

## Approvals don't cross threads

An approval you give in one thread ("run the import with --write")
is not seen by the other.  Each thread asks for its own production
writes, deletes and pushes.  If you want a standing permission for both,
put it in `CLAUDE.md` or memory, not in one conversation.

## Shared memory

Both sessions read the same Claude memory directory, so a memory one
thread writes ("the hand files are in ~/lab/skol") reaches the other.
That is usually what you want; if a thread saves something that is only
true for its own task, ask it to say so in the memory or not to save
it.

## Keeping history bisectable

Commits from the two threads interleave on `main`.  Each commit must
still pass the tests on its own, which is why sessions commit their own
files by path and never a sweep of the tree.  If a bisect lands on a
commit that fails because of the other thread's files, the commit before
it in that thread's sequence is the one to look at; commit messages
naming the Trello card make the threads easy to tell apart in
`git log --oneline`.

## When something does clash

- **Two writers on one database:** stop the later job (by its process
  id, from the thread that started it), let the first finish, and rerun.
  Imports in SKOL are idempotent or report conflicts, so a rerun is
  safe.
- **A file edited by both:** the second thread should have asked; if it
  didn't, `git diff` shows both sets of changes, and the threads can
  each commit their own hunks with `git add -p` from your terminal.
- **A test broken by the other thread:** tell the thread that owns the
  file; the one that noticed it shouldn't fix it.
