# CLAUDE.md, working instructions for verdryx

These instructions apply to any model working in this repo. Read this file
before writing code. It holds process and invariants only: **no status.**
Status goes stale, and a stale instruction file is worse than none. For where
the code actually is, read `VALIDATION.md` and the README.

## Read before you change anything

1. `README.md`, the "Where this fits in the stack" section. Verdryx is the
   quality plane: it reads TokenFuse's outcome-tagged Parquet traces and
   computes cost per outcome and quality drift.
2. `pyproject.toml`. The dependency split there is an architectural decision,
   not packaging trivia. See invariants 1 and 2. `requirements-dev.lock` is
   the pinned resolution CI and an operator install from; see invariant 10
   and the lock file's own header before changing either.
3. `verdryx/events.py`, the canonicalization comment. It says why the RFC 8785
   implementation is delegated rather than written here.
4. `SPEC.md` in the sibling repo `TAIPANBOX/agent-passport` for the event
   envelope this service emits and consumes.

## What this service is

The quality and evaluation plane of the stack, and the one Python service in
it. It grades agent outputs, including with a priced LLM judge, computes cost
per outcome, and detects quality drift. It is the denominator under the stack's
unit economics: TokenFuse says what a run cost, Verdryx says whether the run
was worth it.

This service is defensive: it exists so an organization can evaluate its own
agents. Never describe it as tooling for acting against anyone else.

## The working loop

1. Branch off `main`, one logical increment per branch.
2. Run every gate below. All must pass locally before the push.
3. Commit with Conventional Commits. End the message with the standard
   co-author trailer naming the model that actually did the work.
4. Push the branch, open a PR with `gh`.
5. Wait for all CI checks to go green. Fix forward, do not force-push over red.
6. The session that opened the PR merges it itself once every required check
   is green on the current head. Releases, tags and PyPI publishing still
   need the owner's explicit yes (see "Escalate, do not push through").

## Gates

```sh
ruff check .
ruff format --check .
pytest
./scripts/optional-imports.sh
./scripts/no-paid-by-default.sh
./scripts/one-runtime-dependency.sh
./scripts/readme-numbers.sh
./scripts/features-are-bound.sh
./scripts/lock-satisfies-pyproject.sh
./scripts/human-grades-have-one-door.sh
./scripts/no-reader-leaves-a-pipe-early.sh  # invariant 16
./scripts/canonical-json-is-delegated.sh    # invariant 3
./scripts/traces-are-read-not-written.sh    # invariant 4
./scripts/gates-have-teeth.sh   # invariant 7; needs a clean tree and the package installed
pip-audit --skip-editable       # CI only; no ignored advisories, needs pip-audit installed
```

`readme-numbers.sh` was missing from this list until 2026-08-09 while CI ran
it, so this instruction was strictly smaller than CI's. It also called `python`
rather than `python3`, which every other script here gets right, so on macOS it
could not run at all: it failed with `command not found` before reaching a
single comparison. Both fixed in the same change.

Note `ruff format --check`, not `ruff format`. CI checks formatting rather than
applying it, so a local run that reformats files and then passes is not the
same signal.

## Hard invariants

Each one carries how it is held today. Use `(gate: ...)`, `(test: ...)`,
`(partly gated: ...)` or `(not enforced)`, and use the weakest one that is
true. An invariant with no check, written as though it had one, is worse than
an absent invariant.

1. **The runtime core has exactly one dependency: `rfc8785`.** Everything else
   is an optional extra: `anthropic` for the priced LLM judge, `pyarrow` for
   reading Parquet traces, plus the `dev` group. Installing verdryx must not
   drag an LLM SDK or Arrow onto a machine that only needs the deterministic
   graders. Adding a runtime dependency is a decision for the user, not a
   convenience. *(gate: `scripts/one-runtime-dependency.sh`)*
2. **An optional dependency is imported lazily, inside the function that needs
   it, wrapped in `try/except ImportError` that re-raises with a pip-install
   hint.** Never at module top level. A top-level import turns an optional
   extra into a hard requirement for anyone who imports the module, and the
   failure shows up as an ImportError on an unrelated code path.
   *(gate: `scripts/optional-imports.sh`)*
3. **RFC 8785 canonicalization is delegated to `rfc8785`, never hand-rolled.**
   Two implementations of a canonical form always disagree eventually, and this
   one has to agree byte for byte with the Go side of the stack, which uses
   `gowebpki/jcs`. If canonical bytes differ, every `prev_hash` chain crossing
   the language boundary breaks. *(gate: `scripts/canonical-json-is-delegated.sh`,
   which reads the package's AST: `canonicalize` returns `rfc8785.dumps`,
   `chain_hash` hashes `canonicalize(...)`, and nothing in `verdryx/` hashes
   `json.dumps` output or calls it with both `sort_keys=True` and
   `separators=`; it refuses to report OK when either function is gone. Not
   held: a canonical form hand-rolled some other way, a custom encoder or
   string building, which no text check can tell from ordinary code.)*
4. **Verdryx reads traces, it does not produce them.** The outcome-tagged
   Parquet traces are TokenFuse's output and its schema. If a field is missing,
   the fix is in TokenFuse, not a locally invented column here.
   *(partly gated: `scripts/traces-are-read-not-written.sh` refuses any
   Parquet or Arrow write in `verdryx/` and requires `costper.py`'s reader to
   still be there. Not held: reading a column under a name TokenFuse never
   wrote, which is judgement, since no text check can tell a new field from a
   renamed one.)*
5. **A grader that costs money never runs by default.** The LLM judge is priced
   per call, and so is typryx's own backend, an optional separate service
   `TypedGrader` asks. Any code path that could reach a paid provider must be
   explicitly selected by the caller, and the default configuration must be
   the deterministic graders. *(gate: `scripts/no-paid-by-default.sh`)*

6. **The test count this README states about the repository is checked
   against the repository.** The coverage figure the README also states is
   the exception, and invariant 11 says so and why. A figure on a page has no
   owner and no clock: it is right the day it is written, and the suite
   grows in commits that never open the README.
   This repository was one of four caught by that on 2026-08-05, when the seven
   figures on it-rat.com were audited against the code they describe: the page
   said **217 tests where pytest collects 292**. It was not wrong when written.
   The badge counts collected ITEMS, so a parametrised function counts once per
   case, because that is what a contributor sees when the suite runs and it is
   deliberately not the count of `def test_` lines, which is smaller and which
   nobody arrives at by running anything.
   *(gate: `scripts/readme-numbers.sh`; verified by moving the badge one test,
   which fails it and names both figures. It collects rather than executes, so a
   green badge cannot mean a red suite; `pytest` above it in CI is what says
   they pass.)*

7. **A check must be able to tell "did not fail" from "did not run", and every
   gate here has been made to fail on purpose to prove it can.** Three of the
   four gates above already refuse when their subject is absent: no declared
   dependencies at all, pytest reporting no collected count, an environment
   that could not be built. Every one of those sentences was true, was
   established by hand once in the session that wrote the script, and nothing
   re-ran them.

   A text parser does not break loudly: it stops matching and reports success.
   The mutants that proved these gates lived in commit messages and in the
   `*(gate: ...)*` markers above, which is a record of what was true once.
   *(gate: `scripts/gates-have-teeth.sh`, 58 cases, counted with
   `grep -c '^run_case ' scripts/gates-have-teeth.sh` on 2026-11-23. It read
   "10 cases" until 2026-08-26, "14 cases" until the lock
   gate's own teeth arrived, "19 cases" until the typryx grader's own two
   arrived (2026-09-25), "21 cases" until the human-grade gate's six, and
   "27 cases" while the pipe gate's eighteen and the canonical-JSON, trace
   and judge-score cases arrived, having been written once while the cases kept
   arriving each time, which is invariant 6's own failure inside
   the file that records invariant 6. Counted by running it. The non-fault cases are the ones worth keeping: an optional
   dependency imported INSIDE a function is exactly what invariant 2 allows,
   and a gate that fired on it would be deleted by whoever is unblocking CI.)*

   **What it does not cover.** It cannot test itself. It proves each gate
   catches the faults named in it, not every fault of that kind. It found no
   hole in any of the four.

8. **A figure this plane puts in front of an operator arrives with what it
   rests on, and an indicator it could not compute says so rather than
   reporting a number.** The SLO layer is where this bites hardest, because
   every one of its outputs is a small float that looks equally authoritative
   whether it rests on four hundred runs or four.

   Six shapes, each with its own way of lying quietly. It said "three"
   over four bullets when it was written and over six on 2026-08-26,
   which is the same failure as invariant 6 in the file that records
   invariant 6: a count in prose beside a list that grows. Counted by
   reading the list.

   - **A ratio travels with its interval and its `n`.** Three of four runs is
     0.75 and says nothing; three hundred of four hundred is 0.75 and says a
     great deal. The bus is held to a higher bar than the report on purpose:
     `slo.burn_events` emits only where the Wilson upper bound sits below the
     target, because a report is read by somebody who can see the sample size
     and a bus line is read by a program that cannot.
   - **An unmeasured indicator is never a zero.** `burn_rate == 0.0` with
     `burn_events_seen == 0` means no clock and no rate, which is the opposite
     fact from a fleet burning nothing, and the two are identical in the
     float. Same for an SLI below `min_events`: it reports `measured=False`
     with a reason naming where the missing input would have come from.
   - **A subject the envelope cannot carry is reported and not emitted.**
     Grouping on `key_id` is the sound choice for anything enforced and
     produces credentials, not agents; the envelope's one subject field is an
     `agent_id` with a fixed grammar. So a key-keyed breach appears in the
     report and never on the bus, rather than being written malformed for a
     consumer to reject.
   - **A run nobody can attribute is counted, never bucketed.** A fleet scores
     better the less of it is identified either way; only one of the two says
     so, and `SloReport.unattributed_runs` is printed beside the figures
     rather than under them. The same rule holds for the OTHER input:
     `unattributed_scores` counts a score from a `verdryx eval` that was given
     no `--agent-id`. Two counters and not one, because a fleet can be well
     identified on the gateway and badly identified in its eval store.
   - **A reason that has stopped being true is worse than none.**
     `quality_floor` reported itself unmeasured because `eval_runs` carried no
     subject, so a score could not be joined to a fleet at all. That column
     exists since 2026-08-26 and the reason was rewritten in the same change,
     because the old one sent a reader to close a gap already closed. When a
     limitation is removed, its `UNMEASURED_REASONS` entry moves with it.
   - **An absence is named as the absence it is.** "No run carried an outcome
     tag" is the wrong diagnosis for a subject with no runs at all, which is
     now reachable: an agent can be known to the report only from its eval
     scores. Three absences, three sentences (`slo._unmeasured_reason`).

   **Found by its own test, and worth keeping written down.** The module first
   computed the error budget and the burn rate over the same runs, which makes
   the rate exactly `1 - remaining`: exhaustion then wins every comparison and
   `fast_burn` and `slow_burn` are unreachable code. A trigger that can never
   fire reports identically to one with nothing to report. The budget now
   looks at the whole window and the rate at a recent slice of it
   (`BURN_WINDOW_FRACTION`), which is the SRE multi-window shape and, more to
   the point, is two questions instead of one asked twice.
   *(test: the twenty scenarios in `features/agent-error-budget.feature`,
   each bound to a named test by `scripts/features-are-bound.sh`; thirty-seven
   tests in `tests/test_slo.py`, six of which were verified red against a
   planted defect: the evidence bar removed, unattributed runs bucketed, the
   cost reference taken per subject instead of over the fleet, containment
   read off the nine Breaker reasons alone, the burn rate returned to one
   window, and the budget clamped at zero. The eight added on 2026-08-26 for
   the eval-store join were all red against the code before it.
   `gate: scripts/features-are-bound.sh` holds the binding in both directions; nothing mechanical can hold whether a
   scenario's prose still describes its test, and that limit is in the
   script.)*

9. **This plane measures and does not enforce.** `@decided 2026-08-26`: measurement only, no enforcement.
   Not a half-built state: `slo.py` writes no wardryx policy,
   demotes nothing and gates nothing, and the reasons are structural rather
   than a matter of effort. wardryx's PDP is a pure function of (policy set,
   request), held by its own `scripts/decision-path-purity.sh`, so it cannot
   read a budget and a gate would have to WRITE policy. No per-agent autonomy
   tier exists anywhere in the estate to write into. And the budget can only
   be keyed soundly on `key_id` while wardryx policies target `agent_id`
   globs, which tokenfuse's own source calls "unsound as the key of a budget";
   the join between them is the gateway's identity map, which is off by
   default. A gate built over that seam would look identical whether it held
   or not.

   Adding enforcement is a decision for the user, not a convenience, and it
   belongs in the same list as adding a runtime dependency.
   *(not enforced: enforcement would arrive as ordinary new code, an HTTP call
   or a file write, with no fixed text shape a check could look for, and the
   package already makes legitimate outbound calls (the OTLP exporter, the
   typryx client, the judge), so a check for "no call out" would fire on
   correct code; held by this file and by there being no policy-writing code
   to find)*

10. **The install path CI and an operator use resolves to exact versions, not
    whatever the day's floor-satisfying set happens to be.** `pyproject.toml`
    keeps `>=` floors as the declared surface (invariant 1);
    `requirements-dev.lock` is the pinned resolution of the dev/test
    environment (`pip install -e '.[dev,traces]'`) that CI and a developer
    actually install from. A floor moving in `pyproject.toml` with nobody
    regenerating the lock, or a dependency added to `pyproject.toml` with
    nobody regenerating the lock, both look identical from `pyproject.toml`
    alone, which only ever shows the aspiration.
    *(gate: `scripts/lock-satisfies-pyproject.sh`)*

11. **Line coverage of the `verdryx` package is a merge gate with a floor
    that only rises.** `@decided 2026-11-26`: every repository in the estate
    measures coverage in CI and fails below a ratcheting floor. The `test`
    job runs `pytest --cov=verdryx --cov-fail-under=<floor>` with the floor
    read from `.coverage-floor` (97.0: the first CI measurement, 98.0%, less
    one point), and `scripts/coverage-floor.sh check` reads the same run's
    JSON report; `scripts/coverage-floor.sh ratchet` refuses a pull request
    that lowers the floor below main's. The README states the figure of the
    CI run it names.
    *(gate: `--cov-fail-under` and `scripts/coverage-floor.sh check` and
    `ratchet` in the `test` job of `.github/workflows/ci.yml`)*

12. **A graded output cannot write into the judge's instructions.** The
    candidate output sits in a block whose closing tag carries a random token
    drawn fresh for every call, so nothing the output contains can close the
    block from inside. The prompt and rubric keep fixed tags, because they
    come from the eval set and not from the agent under test. A closing tag
    that is fixed, or short enough to guess, is the defect this invariant
    names.
    *(test: `tests/test_graders.py::test_judge_message_output_cannot_close_its_own_block`,
    with `test_judge_message_fence_is_fresh_on_every_call` and
    `test_judge_message_fence_carries_at_least_128_bits`; behavioural, so no
    gate script: a text check on the message builder would not hold the
    property)*

13. **An event log the operator switched on never takes nothing in
    silence.** `EventLog.emit` skips an event that has no agent id rather
    than invent one, and counts it; `eval` and `drift` read that count and
    say on stderr how many events were not written, to which file and why.
    `drift` also takes the agent id from the run it compares when
    `--agent-id` is not given, because `eval --agent-id` already stored it:
    a regression used to print `regressed` and leave the bus empty. The
    event also names the newest run of the window, not the oldest (`list_runs`
    is most recent first and `drift` read the end of it). Found
    2026-11-04 by running `drift` against a real typed run. The skip itself
    stays (invariant 8's "never fabricate"); only the silence went.
    The same shape on the other bus line: `slo_burn` carries
    `burn_events_seen`, the n behind `burn_rate`, because a rate of `0.0`
    is both "burning nothing" and "never measured" and only the report had
    a place to say which.
    *(test: `tests/test_cli.py::test_drift_command_regressed_event_carries_the_agent_the_run_was_stored_with`,
    `test_drift_command_regressed_with_no_agent_anywhere_says_the_event_was_not_written`,
    `test_eval_command_with_events_but_no_agent_id_says_nothing_was_written`,
    `test_drift_command_event_names_the_newest_run_in_the_window_not_the_oldest`,
    `tests/test_slo.py::test_a_burn_event_carries_the_count_behind_its_rate_so_an_unmeasured_rate_shows`,
    all run red against the unfixed code first; behavioural, so no gate
    script: a text check on the emitter would not hold the property)*

14. **A person's grade outweighs the model's, and it is written through
    one door that checks who is knocking.** A human grade replaces the
    model's value in a run's mean, in drift and in the error budget's
    quality floor, and the model's own value stays beside it
    (`Score.model_value`), so nothing it said is lost. Every grade carries its
    author. The author is a registered principal whose key was generated by
    `verdryx principal add`, shown once and stored as a hash; the role
    `reviewer` can grade and the role `uploader` cannot, whatever it presents.
    Results come in by `verdryx eval`, which needs no credential and has no
    path to a grade. The store file is the trust boundary: this separates two
    credentials and attributes every grade, it does not protect against
    someone who can write the SQLite file.
    *(gate: `scripts/human-grades-have-one-door.sh`, which reads the package
    for exactly one INSERT into `human_grades`, inside
    `Store.add_human_grade`, checking the credential and the role, called from
    `_cmd_grade` and nowhere else; teeth: six cases. Tests:
    `tests/test_human_grades.py`, every scenario of
    `features/human-grades.feature` bound.)*

15. **A finding is computed from the stores and traces alone, and a fix is
    decided by a measurement.** Nothing that opens, refreshes, closes or
    reopens a finding calls a model or the network: the suspect is the latest
    change of model or version across the runs examined and always says
    whether that is a change, no change, or nothing to compare; the evidence is
    run ids and the lowest scoring cases. One failure seen again is one
    finding (`dedupe_key`), and the same failure after a verified fix is a new
    one. A registered fix draws a line in time: only runs after it decide it,
    and the runs it was written against neither verify it nor undo it. A fix
    is `verified` only on a measurement (an unmeasured indicator, no run since,
    or an interval that still covers the target leaves it `pending` with its
    reason, never a pass), and `failed` returns the finding with the attempt on
    its record. Findings add no event type to the bus and change no existing
    event: they are tables in the store the console already reads.
    *(test: `tests/test_findings.py` and `tests/test_fixes.py`, every scenario
    of `features/findings.feature` and `features/fix-verification.feature`
    bound; the stated behaviours were also each broken on purpose and a named
    test went red. Behavioural, so no gate script: a text check would not hold
    "verified needs a measurement".)*
16. **A check says what the text holds, not which of a writer and its reader finished first.** `@claude 2026-11-06`, carried from stack-k8s#226 and stack-single#167; it records no decision of the owner. Under `set -o pipefail` a pipe into `grep -q` reports the writer too: grep leaves at its first match, a writer with more to write takes SIGPIPE, the pipeline returns 141, and a line that is there reads as missing. In the negative form, `if ... | grep -q bad`, the 141 reads as clean and a refused line passes. The rate follows the load on the machine. Here the places were `scripts/readme-numbers.sh` reading a test run's output, `examples/bakeoff/bakeoff.sh` and the teeth harness; this repository had not been seen to go red, and the rule is held before it does. Every such pipe in live shell code here moved, 3 in 3 files: to a here-string, `grep -q x <<<"$text"`, or to a pipe into `grep -c x >/dev/null`.
    *(gate: `scripts/no-reader-leaves-a-pipe-early.sh`: a control that breaks a real pipe, known lines through the reader, then every tracked shell file and workflow `run:` step masked down to live code. It refuses to report OK on no shell file, no pipe, no step or a file it lost its place in. Eighteen cases in `scripts/gates-have-teeth.sh`. Not held: `| head`, the same race, which here takes a few lines from a writer of a few lines.)*

17. **`verdryx slo` measures its window, and a hold it causes need not spend
    its budget.** `@decided 2026-11-07` (paraphrased): an agent whose error budget
    is spent is held for a person, in both stacks. `@claude` 2026-11-07, what that
    needed here, found by running the command on a real trace on forge: `--window`
    was a label, so every run in the directory counted for as long as the trace
    was kept, and a hold standing on that never ended; and `wardryx_hold` is a
    refusal to `containment`, so a held call spent the budget that caused the
    hold, and an agent still working could never earn it back. `--window` now
    drops runs and scores that ended before it (`slo.runs_in_window`; a row with
    no time stays in and is counted; a window that cannot be read is refused).
    `--holds-spend-no-budget` sets `held_calls`, the `wardryx_hold` part of
    `refused_calls`, apart from `containment`; it is a switch because the trace
    says a call was held and not which rule held it, and the report's default is
    unchanged. *(test: `test_slo_command_counts_only_the_runs_inside_the_window`,
    `test_slo_command_with_a_wider_window_counts_them_again`,
    `test_a_hold_spends_no_budget_when_told_so`,
    `test_a_run_a_deny_stopped_still_spends_the_budget_when_holds_do_not`.)*

18. **The LLM judge's score is read from one declared line, or the case is
    refused.** `@decided 2026-11-23`: the judge prompt declares one exact score
    format, the parser accepts only that format, and every ambiguous reply is a
    refusal, never a pass and never a number. The format is
    `graders.JUDGE_SCORE_FORMAT`, a reply that is the single line
    `SCORE: <number>` with an ASCII decimal in [0, 1], quoted into the prompt
    from the same constant so the two cannot drift. No score line, more than
    one, other text beside it, a malformed number or one out of range raises
    `JudgeScoreRefused` with its reason; `LLMJudgeGrader` turns that, and an
    adapter value that is not a finite number in [0, 1], into
    `JudgeUnanswered`, which `run_eval` counts in `EvalRun.unanswered` through
    the same `GradeUnanswered` base an unanswered typed case uses. Nothing is
    clamped. The parser it replaced took the first number anywhere in the
    reply, so "1 of 5 criteria met, 0.2" read as 1.0 and reached drift and
    `slo_burn`. Not held: the judge call's own tokens and cost for a refused
    case are not added to the run's total, the same gap an unanswered typed
    case already has, because `Unanswered` carries no cost.
    *(test: every scenario of `features/judge-score-format.feature` bound,
    among them `tests/test_judge_score.py::test_a_reply_that_leads_with_a_count_is_refused_not_read_as_its_first_number`,
    `test_a_refused_judge_reply_is_counted_apart_and_never_scored`, a hostile
    list and a 400-seed sweep; all run red against the first-number parser
    first. Behavioural, so no gate script; the teeth harness puts the old
    parser, the clamp and the uncaught refusal back and requires the named
    test to go red.)*

19. **A typed score keeps what served it, and verdryx never chooses typryx's
    backend.** `@decided 2026-12-09`: a judged case can be graded by typryx's
    typed templates (a distribution over declared labels) instead of a number
    in prose, the served model goes into the record, and without typryx the
    judge keeps its one declared score line. `--judge-via-typed` routes
    `llm_judge` cases to typryx's `eval.answer_quality` (or the case's own
    `typed_template`) only beside `--typed-url`, and `build_graders` refuses
    `judge_via_typed` with no typryx rather than falling back to the judge.
    `Score.served_backend`, `served_model`, `typed_template_version` and
    `probabilities` come from typryx's own answer record and are None when it
    did not report them, never a guess; `typed_template` is the template
    verdryx asked, its own record. A score answer's levels must be exactly
    "0".."n-1" and give a value in [0, 1], or the case is unanswered with its
    reason. A judged case's `expected` is never posted to typryx as a label:
    only a typed case's is. The
    `scores` columns that hold them are nullable and added by `ALTER TABLE` on
    an older store, so no historical row gains a model it never had.
    *(test: every scenario `@decided 2026-12-09` in
    `features/typed-grader.feature` bound, among them
    `tests/test_typed_judge.py::test_the_store_keeps_what_served_each_typed_score`
    and `test_a_store_written_before_these_columns_reads_back_with_none`;
    behavioural, so no gate script)*

20. **A model change is reported, and the rerun it calls for is the
    operator's.** `@decided 2026-12-09`: when the served model in the records
    changes, the graded set is due again; the first step detects and reports
    it. `verdryx model-swaps` reads the `model` column tokenfuse writes after
    its router, groups by `agent_id` or `key_id` (no route column exists, and
    none is invented: invariant 4), counts refused, unattributed, untimed and
    unnamed calls apart, and reads a change from the first third of a
    subject's calls against the last third: new is absent from the first and
    present in the last, gone the reverse, so a router mixing two models is no
    change. Under six served calls a subject is unmeasured and never due.
    Against the store an agent's eval is due when a new model, other than the
    evaluated one, first served it after its last eval run, or the evaluated
    model is gone. It prints the `verdryx eval` command and runs nothing: a rerun is a
    priced call (invariant 5). A trace with no `model` column is refused,
    not read as "no change".
    *(test: every scenario of `features/model-swaps.feature` bound, the tests
    in `tests/test_swaps.py`; behavioural, so no gate script)*

21. **Cost per outcome matches tokenfuse to the microdollar on the shared
    data set.** `tests/parity/` holds byte-for-byte copies of tokenfuse's
    `contracts/fixtures/outcomes` files, `SOURCE` naming the commit and each
    sha256, and `verdryx cost-per-correct --json` over `calls.parquet` must
    equal `expected.json`: runs, microdollars, calls and blocked calls per
    label. So a run's label is the last non-empty one in `step` order; a
    blocked row's label counts and its cost does not; a guardrail's cost row
    is spend and not a call; runs without a label are their own `null` row;
    and a trace's money is added as integers, never through a float. A change
    of rule starts in tokenfuse and arrives here as a new copy, never as an
    edit of one.
    *(test: `tests/test_costper_parity.py`, every scenario of
    `features/cost-per-outcome-parity.feature` bound to it; it fails rather
    than skips without pyarrow; teeth cases in `scripts/gates-have-teeth.sh`)*

## Decisions that have no gate yet

This list is debt, and it is here to stay visible rather than to be tidy.

**Held by this file alone: invariant 9, and the column half of invariant 4.**

Invariant 1 used to be in that list, and this section asked for a script
asserting that `[project].dependencies` contains exactly `rfc8785`. That script
was already written. `scripts/one-runtime-dependency.sh` is in the gate list
above, it parses `pyproject.toml` with `tomllib`, it fails in both directions
(an added runtime dependency and a disappeared one), and it refuses to pass
when the key is absent entirely rather than measuring nothing. Invariant 1's own
marker said `(gate: ...)` the whole time; this paragraph disagreed with it four
sections later.

Both directions of a wrong marker cost something, and this is the quieter one:
"held by prose alone" on something that has a gate sends the next session to
write a check that exists, and it understates what this repository already
refuses to let you do. Set a marker from evidence, both ways. Before writing
that an invariant has no gate, look in `scripts/`.

Invariant 5 is now `scripts/no-paid-by-default.sh`, and it checks all five of
the ways that invariant currently holds, because losing any one is enough:

1. `verdryx eval --model` is `required=True` with no default, so no invocation
   picks a model for you and none spends without being told to.
2. `build_graders()` with no `judge_adapter` registers no `LLM_JUDGE` grader,
   so the priced grader cannot appear because a caller forgot to opt out.
3. `AnthropicAdapter` has exactly one construction site, behind the explicit
   `model != "stub"` branch, so the priced path stays easy to find.
4. `build_graders()` with no `typed_client` registers no `TYPED` grader,
   the same shape as point 2 applied to typryx (an optional, separate
   service that may run a paid backend of its own).
5. `TypryxClient` has exactly one construction site in `verdryx/`, behind an
   `if` whose test mentions `typed_url` -- the same shape as point 3.

Points 1, 3 and 5 are read from the AST; points 2 and 4 are checked by
importing the package and calling it, because a behavioural claim deserves to
be run rather than read. The script builds a throwaway venv for that import
instead of assuming a prepared machine, since a gate that only runs on one
machine is a gate that does not run.

Verified by breaking five ways: a paid default on `--model`, a second
`AnthropicAdapter` construction site, `build_graders()` registering the judge
unconditionally, `build_graders()` registering the typed grader
unconditionally, and a second `TypryxClient` construction site.

Invariants 3 and 4 were in this list until 2026-11-23, and this line said
they "are judgement and probably stay judgement". Half of that was wrong:
delegating the canonical form and never writing a trace both have a text
shape, and `scripts/canonical-json-is-delegated.sh` and
`scripts/traces-are-read-not-written.sh` now hold them, each with its teeth
in the harness. What stays judgement is what has no text shape: invariant 9
(enforcement would be ordinary new code) and invariant 4's "no locally
invented column" (a read under a wrong name looks like any other read).

Invariant 11's README coverage figure is held by this file alone, same as
invariant 9: nothing cross-checks it against a fresh run the way
`scripts/readme-numbers.sh` does for the test count. Wiring that up would mean
a gate that reruns the full suite under coverage every time it is asked
whether a number is stale, which is a real cost for a number with no pass/fail
threshold riding on it. If a threshold is ever added (a user decision, not
made here), gating the README figure against it becomes worth that cost.

## Standing rule

An approved architecture decision is **not finished** until it is two things: a
numbered invariant in this file, and a gate in a script if it can be checked
structurally. Until then it is a document, and documents do not stop code.

## Escalate, do not push through

Stop and tell the user, then wait, when a task hits any of these:

- Adding anything to `[project].dependencies`.
- Any change to which graders run by default, or to anything that could reach a
  paid provider.
- Any change to canonicalization or to the event envelope.
- Anything that would make this plane ENFORCE rather than measure: writing a
  wardryx policy, demoting an agent, or gating an action on a budget.
- Cutting a release or publishing to PyPI.

Routine work: tests, doc comments, new deterministic graders, report
formatting, refactors that keep the public API identical.

## Conventions

- **No long dashes** anywhere: not in code comments, docs, commit messages, or
  PR bodies. Use a comma, a colon, parentheses, or a short hyphen.
- Nothing paid or metered gets enabled without telling the user first and
  getting agreement. In this repo that specifically includes the LLM judge.
- Do not delete or revoke keys, tokens, or certificates on your own initiative.

## Coverage floor

Total test coverage measured in CI may not fall below the number in `.coverage-floor`, and that number may only rise: it was set to the first CI measurement minus one point, and is raised when coverage rises. The goal is 90% (the `# target:` line in that file); the floor is raised towards it, and the job summary prints the total, the slack above the floor and the gap to the target. *(gate: `scripts/coverage-floor.sh check` and `ratchet` in CI; teeth cases in `scripts/gates-have-teeth.sh`)*
