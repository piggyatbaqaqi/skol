* Every new module foo.py needs a pytest-compatible foo_test.py that exercises every function and method. Run each new test module and confirm that all tests in it pass.
* Python code formatting follows PEP-8.
* All new code gets PEP 484 and PEP 526 type annotation. New code needs to pass mypy type checking.
* New markdown documents live in docs/ unless otherwise requested.
* Functional tests live in tests/ and need not be pytest compatible.
* Survey scripts, which select data for a person to review (for example a hand-label pass), live in `tests/surveys/` as `survey_<topic>.py`. They need no `_test.py`: the review of their output checks them. Commit the script that produced each review file, so the selection can be reproduced.
* All pulldown menus use react-select.
* Check every change into git with useful comments.
* Every program in bin that generates a redis key should be added to the bin/rebuild_redis script.
* A missing package on production is a packaging error.
* Update docs/api-reference.md every time we change REST APIs.
* Priority order of CLI parameters is CLI --<parameter>, environment variable <PARAMETER>, config file (if we have one), and finally hardcoded default.
* `bin/` CLIs parse strictly: build the parser with `parents=[common_parser()]` and call `parse_args()`, then `get_env_config(cli_args=args)` — never `parse_known_args()` (it silently swallows typo'd flags). Justify any deliberate subprocess passthrough with a `# pragma: argparse-passthrough` comment. Single-use flags stay out of `common_parser()`. See `docs/bin-argparse-strict.md`.
* Changes are made with TDD. Write tests first, get them confirmed by a human, commit to git, and then make the test pass with an implementation.
* When failing tests are checked into git, they get pytest xfail tags so the head always has all tests passing--this allows bisect bug searches.
* A correllary of the last two constraints is that we need to implement bare skeletons of implementations so that there's enough to import--we can not xfail an import failure.
* Whenever we create a new CouchDB database, please update docs/couchdbs.md.
* Programs that are needed for one time fixes go in fixes/ rather than bin/.
* Please don't check credentials (especially passwords) into git.
* Keep wheel versions and their corresponding deb versions in sync.
* Prompt me about writing a skill if you see the same basic procedure happening at least 3 times.
* Detector work: pathology + poster-child cases live in `tests/fixtures/pathologies.json` with prose narrative in `docs/data_quality_production_v4_model.md`. Every taxon referenced in the memo needs a fixture entry. Conventions and walkthrough in `tests/fixtures/README.md`.
* Fix preexisting mypy and flake8 fixes when you find them. Make sure the fixes are in their own commit.
* State the disposition of every finding: what was recorded (class or identifier), where (file and section), and the commit. A git hash alone is not a disposition.
* The disposition covers everything reported in that response. Name anything you chose not to record, with the rationale.
* Refining a UI tool is fine; a radical change of a tool's behaviour is a new tool, and the old one stays until usage data says otherwise. See `docs/plans/result-splitting-features.md`.
* More than one development session works in this checkout and on this machine at once. Advice for the operator is in `docs/multi-thread-development.md`; the rules for every session are:
  * Stage and commit only your own changes, by path: `git add -- <paths>` for new files, then `git commit -F <msgfile> -- <paths>`. Never `git add -A`, `git add .`, `git commit -a` or a bare `git commit`; another session's staged or unstaged work would ride along.
  * Never discard or hide changes you didn't make: no `git stash`, `git checkout -- <path>`, `git restore`, `git reset --hard` or `git clean`. For a before/after comparison, `git worktree add` a detached checkout in your scratchpad and remove it when done.
  * Amend or rebase only your own unpushed commit, and check `git log -1` first: another session may have committed since.
  * Before editing a file, check `git status` and `git diff -- <file>`. Uncommitted changes you didn't make mean another session is working there: ask the operator before touching it, and keep lint or formatting fixes out of it.
  * A test that fails in code you didn't touch may be another session's work in progress. Report it with the file's `git status`; don't fix it.
  * Leave `.build-number`, `django/.build-number` and `advanced-databases/couchdb/etc/local.ini` out of your commits unless asked.
  * Shared state outside git (local CouchDB databases, the hand files in `~/lab/skol`, the GPU, Redis) has one writer at a time. Before a long-running write or GPU job, check that no other session is running one against the same target (`ps`, `nvidia-smi`, the card's Trello comments), and say on the Trello card what you started and its process id. Stop only processes you started.
  * Work from a Trello card. Read its recent comments for another session's claim before starting, and comment when you start and when you stop.
  * Keep scratch files in your own session's scratchpad, not in the checkout.
