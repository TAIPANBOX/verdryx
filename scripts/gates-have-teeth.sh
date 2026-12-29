#!/usr/bin/env bash
# Checks that the gates in `scripts/` still FAIL on the faults they exist to
# catch, still PASS on what they must not catch, and REFUSE to report success
# when they measured nothing at all.
#
# WHY
#
# Every gate here parses text, and a text parser does not break loudly: it
# stops matching and reports success. The mutants that proved each one existed
# as prose, in commit messages and in the `*(gate: ...)*` markers in CLAUDE.md,
# which is a record of what was true once. Nothing ran them again.
#
# A gate that has quietly stopped catching anything looks exactly like a gate
# with nothing to catch, and stays that way until the fault it guards ships.
#
# WHY THE THIRD PROPERTY IS SEPARATE FROM THE FIRST
#
# Three of these four gates already refuse when their subject is absent: no
# declared dependencies at all, pytest reporting no collected count, an
# environment that could not be built. Every one of those sentences was true,
# was established by hand once in the session that wrote the script, and
# nothing re-ran them. A check that cannot tell "did not fail" from
# "did not run" is the most expensive recurring mistake in this estate's
# tooling, and it lives in tooling rather than product code because tooling is
# where a silent pass looks like a result.
#
# HOW IT MUTATES WITHOUT LEAVING A MESS
#
# It edits tracked files in place, so it refuses to start unless the tree is
# clean, restores with `git checkout` after every case, restores again from a
# trap on any exit path including a kill, and asserts the tree is clean before
# reporting success.
#
#
# A GATE THAT IS ALREADY FAILING CANNOT BE JUDGED
#
# No case proves anything if the gate was already failing before the mutation.
# So every case runs the gate on the UNMUTATED tree first and reports
# UNJUDGEABLE. Found on 2026-08-09 in it-rat, where one gate was legitimately
# red and a case against it would have been indistinguishable from a working
# one.
#
# It covered only the fail-cases at first, which left the mirror of the same
# bug: on a red gate a pass-case reports OVEREAGER, "the gate failed on
# something it must not catch", and sends the reader to look at a harmless
# mutation. The verdict was being given without the predicate it depends on.
#
# A MUTATION THAT DID NOT APPLY PROVES NOTHING
#
# Every edit asserts it changed the file. A case whose edit applied nothing is
# a failure here, not a pass. That is not hypothetical: five such mutations
# were caught across idryx and tokenfuse on 2026-08-09, and three of the five
# had been verified BY HAND against the same gate minutes earlier. The hand
# version and the harness version differ only in how many layers of quoting sit
# between the text and python, which is exactly the difference nobody sees.

set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

# The gates here collect the test suite and build an environment, so they need
# the package installed. Without it they report "measured nothing", correctly,
# and every case below would fail for that reason rather than for the one it is
# about, which is a worse diagnosis than the fault.
if ! python3 -c 'import rfc8785, pytest' 2>/dev/null; then
	printf 'this repo\x27s gates need the package installed to measure anything.\n'
	printf 'they say so themselves rather than passing quietly, which is the\n'
	printf 'property this harness checks, so it cannot run without it either:\n'
	printf '    pip install -e ".[dev]"\n'
	exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
	printf 'this script mutates tracked files, so it needs a clean tree.\n'
	printf 'commit or stash first; it restores with `git checkout` and cannot\n'
	printf 'tell your edits from its own.\n'
	exit 1
fi

# Untracked files too: a mutation may RENAME a tracked file, and `git checkout`
# restores the original while leaving the new name behind. And the INDEX, since
# a gate may read `git ls-files` rather than the disk, so a mutation has to move
# the file in both. Safe because this
# script refuses to start unless the tree is clean, so anything untracked
# during a run was created by the run. `-x` is deliberately absent: ignored
# build output is not ours to delete.
restore() {
	git reset -q --hard HEAD 2>/dev/null
	git clean -fdq 2>/dev/null
}
baseline_dir="$(mktemp -d)"

# One trap for both, because a second `trap ... EXIT` REPLACES the first
# rather than adding to it. Writing them separately disarmed `restore` on
# every interrupt path, which would leave a mutated tree behind on Ctrl-C.
cleanup() {
	restore
	rm -rf "$baseline_dir"
}
trap cleanup EXIT INT TERM


failures=0
cases=0

# run_case <name> <expect: fail|pass> <gate> <python edit> [required output]
#
# The needle separates "it failed" from "it failed for the reason this case is
# about". Without it, a case expecting failure is satisfied by any failure,
# including one this harness caused itself.
run_case() {
	local name="$1" expect="$2" gate="$3" edit="$4" needle="${5:-}"
	cases=$((cases + 1))

	# The baseline applies to EVERY case, not only the ones expecting a failure.
	# It was `fail`-only until 2026-08-09, which left the mirror of the bug it was
	# written for: on a gate that is already red, a `pass` case reports OVEREAGER,
	# "the gate failed on something it must not catch", and sends the reader to
	# look at a harmless mutation while the gate was failing without it. Neither
	# verdict means anything on a red gate, so neither is given.
	skip_baseline=0
	if [ "$expect" = fail_env ]; then
		# `fail` with the baseline skipped, for cases whose fault IS the command
		# rather than a mutation: red before and after is the point there.
		expect=fail
		skip_baseline=1
	fi

	if [ "$skip_baseline" = 0 ]; then
		local key base_out
		key="$baseline_dir/$(printf '%s' "$gate" | cksum | tr -d ' ')"
		if [ ! -f "$key" ]; then
			if eval "$gate" >/dev/null 2>&1; then printf 'green' >"$key"; else printf 'red' >"$key"; fi
		fi
		base_out="$(cat "$key")"
		if [ "$base_out" = red ]; then
			printf 'UNJUDGEABLE  %s\n             the gate is already failing on a clean tree, so neither a\n             failure nor a pass after the mutation would prove anything\n' "$name"
			failures=$((failures + 1))
			return
		fi
	fi

	if ! python3 -c "$edit"; then
		printf 'BROKEN  %s\n        its mutation did not apply, so this case proved nothing\n' "$name"
		failures=$((failures + 1))
		restore
		return
	fi

	local out rc
	out=$(eval "$gate" 2>&1)
	rc=$?
	restore

	# Exit code first, then wording. Checking the needle before the expectation
	# turns "it did not fail at all" into "it failed for the wrong reason",
	# which sends the reader to look at prose when the gate is toothless.
	if [ "$expect" = fail ] && [ "$rc" -ne 0 ] && [ -n "$needle" ] &&
		! grep -qF -- "$needle" <<<"$out"; then
		printf 'WRONG REASON  %s\n              it failed, but not saying: %s\n' "$name" "$needle"
		failures=$((failures + 1))
		return
	fi
	if [ "$expect" = fail ] && [ "$rc" -eq 0 ]; then
		printf 'TOOTHLESS  %s\n           the gate passed on a fault it exists to catch\n' "$name"
		failures=$((failures + 1))
	elif [ "$expect" = pass ] && [ "$rc" -ne 0 ]; then
		printf 'OVEREAGER  %s\n           the gate failed on something it must not catch\n' "$name"
		failures=$((failures + 1))
		printf '%s\n' "$out" | head -4 | sed 's/^/           /'
	else
		printf 'ok  %-58s (%s)\n' "$name" "$expect"
	fi
}

py() { printf 'def edit(p, a, b):\n    s = open(p).read()\n    assert a in s, "pattern not found in " + p\n    open(p, "w").write(s.replace(a, b, 1))\n%s\n' "$1"; }

echo "=== faults each gate must catch ==="

# The invariant is that installing verdryx drags in nothing but rfc8785.
# --- the scenarios stay bound to tests ---------------------------------------
#
# Three faults and one non-fault. The non-fault matters as much as the others:
# this gate greps for `def <name>(` under tests/, and a version that also
# matched a name mentioned in prose would fire on the feature file's own
# comments, which is how a useful gate gets deleted by whoever is unblocking CI.

run_case "features-are-bound: a binding names a test that is gone" fail \
	'./scripts/features-are-bound.sh' \
	"$(py 'edit("features/agent-error-budget.feature", "@test:test_wilson_widens_on_a_small_sample", "@test:test_wilson_widens")')" \
	"names no test"

run_case "features-are-bound: a scenario with nothing behind it" fail \
	'./scripts/features-are-bound.sh' \
	"$(py 'edit("features/agent-error-budget.feature", "  # @test:test_the_error_budget_goes_negative_rather_than_clamping\n", "")')" \
	"proves nothing"

run_case "features-are-bound: a scenario renamed is still bound" pass \
	'./scripts/features-are-bound.sh' \
	"$(py 'edit("features/agent-error-budget.feature", "Scenario: A ratio without its sample size is not evidence", "Scenario: a ratio needs its sample size")')"

run_case "one-runtime-dependency: a second runtime dependency" fail \
	'./scripts/one-runtime-dependency.sh' \
	"$(py 'edit("pyproject.toml", "dependencies = [\"rfc8785>=0.1.4\"]", "dependencies = [\"rfc8785>=0.1.4\", \"pyarrow>=14.0\"]")')" \
	"is a runtime dependency"

# The reverse: the allow-list describing a package that no longer exists.
run_case "one-runtime-dependency: the one dependency gone" fail \
	'./scripts/one-runtime-dependency.sh' \
	"$(py 'edit("pyproject.toml", "dependencies = [\"rfc8785>=0.1.4\"]", "dependencies = [\"pyarrow>=14.0\"]")')" \
	"is gone from the runtime dependencies"

run_case "optional-imports: an optional dependency imported at module level" fail \
	'./scripts/optional-imports.sh' \
	"$(py 'edit("verdryx/cli.py", "import argparse", "import argparse\nimport anthropic")')" \
	"imports optional"

# A priced model reaching the default path is what this gate is for, and
# `required=True` with no default is what keeps it off that path.
run_case "no-paid-by-default: --model stops being required" fail \
	'./scripts/no-paid-by-default.sh' \
	"$(py 'edit("verdryx/cli.py", "        \"--model\",\n        required=True,", "        \"--model\",\n        required=False,")')" \
	"no longer required=True"

run_case "no-paid-by-default: --model acquires a default" fail \
	'./scripts/no-paid-by-default.sh' \
	"$(py 'edit("verdryx/cli.py", "        \"--model\",\n        required=True,", "        \"--model\",\n        required=True,\n        default=\"claude-opus-5\",")')" \
	"has a default of"

# The typryx cousin of the two cases above: build_graders() registering the
# TYPED grader unconditionally is the exact shape that made LLM_JUDGE's own
# check necessary, applied to a second external, possibly-paid service.
run_case "no-paid-by-default: build_graders registers TYPED unconditionally" fail \
	'./scripts/no-paid-by-default.sh' \
	"$(py 'edit("verdryx/graders.py", "    if typed_client is not None:\n        graders[GraderKind.TYPED] = TypedGrader(typed_client)\n", "    graders[GraderKind.TYPED] = TypedGrader(typed_client)\n    if typed_client is not None:\n")')" \
	"registered a TYPED grader"

# A second TypryxClient construction site, anywhere in verdryx/, not behind
# the --typed-url branch -- the same shape as a second AnthropicAdapter site.
run_case "no-paid-by-default: a second TypryxClient construction site" fail \
	'./scripts/no-paid-by-default.sh' \
	"$(py 'edit("verdryx/cli.py", "def _read_key_file(path: str) -> str:", "_SECOND_TYPRYX_CLIENT_FOR_TEETH_TEST = TypryxClient(\"http://127.0.0.1:1\", \"unused\")\n\n\ndef _read_key_file(path: str) -> str:")')" \
	"constructed in 2 place"

run_case "readme-numbers: a stale test badge" fail \
	'./scripts/readme-numbers.sh' \
	"$(py 'import re
s = open("README.md").read()
m = re.search(r"badge/tests-(\d+)-", s)
assert m, "no test badge in README.md"
open("README.md","w").write(s.replace(m.group(0), "badge/tests-%d-" % (int(m.group(1))+7), 1))')" \
	"badge"

# --- the lock actually resolves what pyproject.toml declares ----------------
#
# Two faults: a pinned version older than its own floor, and a dependency
# pyproject.toml names that the lock never pins at all. Both look identical
# to a reader of pyproject.toml alone, which only ever shows the aspiration.

run_case "lock-satisfies-pyproject: a pin older than its own floor" fail \
	'./scripts/lock-satisfies-pyproject.sh' \
	"$(py 'edit("requirements-dev.lock", "rfc8785==0.1.4", "rfc8785==0.1.3")')" \
	"older than pyproject.toml's floor"

run_case "lock-satisfies-pyproject: a dependency the lock never pins" fail \
	'./scripts/lock-satisfies-pyproject.sh' \
	"$(py 'edit("requirements-dev.lock", "pytest==9.2.0\n", "")')" \
	"does not pin it"

# A dependency with no `>=` floor at all used to be invisible to `wanted`,
# built only from floor-bearing entries: it never resolved to anything, so a
# bare name added to pyproject.toml and never pinned in the lock passed
# silently. `wanted` now carries every declared name, floor `None` where
# there is none, and presence is checked for all of them.
run_case "lock-satisfies-pyproject: a bare (no-floor) dependency missing from the lock" fail \
	'./scripts/lock-satisfies-pyproject.sh' \
	"$(py 'edit("pyproject.toml", "\"jsonschema>=4.20\",", "\"jsonschema>=4.20\",\n    \"bare-unpinned-dep\",")')" \
	"does not pin it"

# A hand-rolled version compare read only the leading digits of each
# dot-separated chunk, so `8.0rc1` and `8.0` compared equal: PEP 440 says
# `8.0rc1 < 8.0`, a pre-release is strictly older than the release it leads
# up to. `packaging.version.Version` gets the ordering right.
run_case "lock-satisfies-pyproject: a pre-release pin reads as satisfying its floor" fail \
	'./scripts/lock-satisfies-pyproject.sh' \
	"$(py 'edit("requirements-dev.lock", "pytest==9.2.0", "pytest==8.0rc1")')" \
	"older than pyproject.toml's floor"

# --- cost per outcome is tokenfuse's figure (invariant 21) ----------------------
#
# The gate is the parity test itself. Each fault is one rule of the shared data
# set broken in the reader, or a copy that is no longer tokenfuse's bytes.
# Bytecode is off so a mutant is never served from a cache of the clean file.

parity='PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider tests/test_costper_parity.py'

run_case "parity: a guardrail row counted as a call" fail "$parity" \
	"$(py 'edit("verdryx/costper.py", "calls.get(run_id, 0) + (row.decision not in _COST_ONLY_DECISIONS)", "calls.get(run_id, 0) + 1")')" \
	"test_a_guardrail_row_is_spend_and_not_a_call"

run_case "parity: a guardrail row counted as a served call" fail "$parity" \
	"$(py 'edit("verdryx/costper.py", "            if decisions[i] in _COST_ONLY_DECISIONS:\n                continue\n", "")')" \
	"test_a_guardrail_row_is_not_a_served_call"

run_case "parity: a blocked row's estimate counted as spend" fail "$parity" \
	"$(py 'edit("verdryx/costper.py", "0 if _is_blocked_decision(row.decision) else row.cost_microusd\n        )", "row.cost_microusd\n        )")')" \
	"test_a_blocked_rows_label_counts_and_its_cost_does_not"

run_case "parity: the first label wins instead of the highest step's" fail "$parity" \
	"$(py 'edit("verdryx/costper.py", "winner[run_id] = row.outcome", "winner.setdefault(run_id, row.outcome)")')" \
	"test_the_label_is_that_of_the_highest_step"

run_case "parity: a trace's total goes through a float" fail "$parity" \
	"$(py 'edit("verdryx/costper.py", "total = sum(r[\"cost_microusd\"] for r in runs)", "total = round(sum(r[\"cost_usd\"] for r in runs) * _MICRO_PER_USD)")')" \
	"test_a_total_from_a_trace_never_passes_through_a_float"

run_case "parity: each record is rounded before the sum" fail "$parity" \
	"$(py 'edit("verdryx/costper.py", "sum((_record_microusd(r[\"cost_usd\"]) for r in runs), Decimal(0))", "sum((_record_microusd(r[\"cost_usd\"]).to_integral_value() for r in runs), Decimal(0))")')" \
	"test_a_total_from_records_is_rounded_once_not_per_record"

run_case "parity: a copy edited by hand" fail "$parity" \
	"$(py 'edit("tests/parity/expected.json", "6018159", "6018160")')" \
	"test_the_copies_are_the_bytes_source_names"

run_case "parity: a comment in the reader changed" pass "$parity" \
	"$(py 'edit("verdryx/costper.py", "# None is \"never tagged\"", "# None means \"never tagged\"")')"

echo
echo "=== and what they must NOT catch ==="

# The lazy import is the whole point of the optional-dependency invariant: the
# adapter may exist, it may not be imported until somebody asks for it.
run_case "optional-imports: an optional dependency imported inside a function" pass \
	'./scripts/optional-imports.sh' \
	"$(py 'edit("verdryx/cli.py", "import argparse", "import argparse\n\n\ndef _unused_lazy_import():\n    import anthropic\n\n    return anthropic\n")')"

run_case "one-runtime-dependency: another optional group added" pass \
	'./scripts/one-runtime-dependency.sh' \
	"$(py 'edit("pyproject.toml", "traces = [\"pyarrow>=14.0\"]", "traces = [\"pyarrow>=14.0\"]\nspare = [\"jsonschema>=4.20\"]")')"

echo
echo "=== and the one this estate learned the hard way ==="
echo "    a gate whose subject is gone must SAY so, not report OK on nothing"

run_case "one-runtime-dependency: no declared dependencies at all" fail \
	'./scripts/one-runtime-dependency.sh' \
	"$(py 'edit("pyproject.toml", "dependencies = [\"rfc8785>=0.1.4\"]", "")')" \
	"measured nothing"

run_case "readme-numbers: no badge left to compare against" fail \
	'./scripts/readme-numbers.sh' \
	"$(py 'import re
s = open("README.md").read()
m = re.search(r"badge/tests-\d+-", s)
assert m, "no test badge in README.md"
open("README.md","w").write(s.replace(m.group(0), "badge/nothing-", 1))')" \
	"nothing to compare against"

run_case "features-are-bound: the subject taken away entirely" fail \
	'./scripts/features-are-bound.sh' \
	"$(py 'import shutil; shutil.rmtree("features")')" \
	"not a pass"

run_case "lock-satisfies-pyproject: the lock file taken away entirely" fail \
	'./scripts/lock-satisfies-pyproject.sh' \
	"$(py 'import pathlib; pathlib.Path("requirements-dev.lock").unlink()')" \
	"measured nothing"

# --- a human grade has exactly one door ----------------------------------------
#
# Four faults, one non-fault, one subject taken away. The non-fault matters: a
# gate that fired on a READ of human_grades would be deleted by whoever is
# unblocking CI, and reading the table is what the hydration does all day.

run_case "human-grades-have-one-door: a second INSERT into human_grades" fail \
	'./scripts/human-grades-have-one-door.sh' \
	"$(py 'edit("verdryx/cli.py", "import argparse\n", "import argparse\n_SECOND = \"INSERT INTO human_grades (run_id) VALUES (1)\"\n")')" \
	"a second place"

run_case "human-grades-have-one-door: the door stops checking the role" fail \
	'./scripts/human-grades-have-one-door.sh' \
	"$(py 'edit("verdryx/store.py", "if principal.role != ROLE_REVIEWER:", "if principal.role != principal.role:")')" \
	"does not check the role"

run_case "human-grades-have-one-door: the door stops checking the credential" fail \
	'./scripts/human-grades-have-one-door.sh' \
	"$(py 'edit("verdryx/store.py", "principal = self._verified_principal(author, key)", "principal = Principal(author, ROLE_REVIEWER, datetime.now(tz=UTC))")')" \
	"does not check the credential"

run_case "human-grades-have-one-door: the upload path calls the door" fail \
	'./scripts/human-grades-have-one-door.sh' \
	"$(py 'edit("verdryx/cli.py", "        store.save_run(run)\n", "        store.save_run(run)\n        store.add_human_grade(run.id, \"x\", 1.0, author=\"a\", key=\"k\")\n")')" \
	"outside _cmd_grade"

run_case "human-grades-have-one-door: a read of human_grades elsewhere" pass \
	'./scripts/human-grades-have-one-door.sh' \
	"$(py 'edit("verdryx/cli.py", "import argparse\n", "import argparse\n_READ = \"SELECT * FROM human_grades\"\n")')"

run_case "human-grades-have-one-door: the door taken away entirely" fail \
	'./scripts/human-grades-have-one-door.sh' \
	"$(py 'edit("verdryx/store.py", "def add_human_grade(", "def add_human_grades(")')" \
	"measured nothing"

# Invariant 16. Under pipefail a pipe into grep -q fails when the writer is still writing, so a healthy tree
# goes red at random on a loaded machine. The first cases plant the construct; the middle ones are what
# must not be flagged; the last ones break the gate itself, because a reader that has stopped matching
# reports what a clean tree reports.

run_case "no-reader-leaves-a-pipe-early: a gate pipes its text into grep -q again" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/readme-numbers.sh", "if grep -qE \x27^!+ Interrupted|errors? during collection|^ERROR \x27 <<<\"$out\"; then", "if printf \x27%s\\n\x27 \"$out\" | grep -qE \x27^!+ Interrupted|errors? during collection|^ERROR \x27; then")')" \
	'scripts/readme-numbers.sh:'

run_case "no-reader-leaves-a-pipe-early: the pipe is carried over a line" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\nprintf \x27%s\\n\x27 \"$x\" \\\n  | grep -q y\n")')" \
	'scripts/lock-satisfies-pyproject.sh:'

run_case "no-reader-leaves-a-pipe-early: a workflow step reads through the pipe" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit(".github/workflows/ci.yml", "run: ./scripts/readme-numbers.sh", "run: printf x | grep -q x")')" \
	'.github/workflows/ci.yml:'

run_case "no-reader-leaves-a-pipe-early: the words are only in a comment" pass \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\n# printf x | grep -q x\n")')"

run_case "no-reader-leaves-a-pipe-early: the words are a command handed to another shell" pass \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\nsh -c \"printf x | grep -q x\"\n")')"

run_case "no-reader-leaves-a-pipe-early: the words are in a here-document" pass \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\ncat <<\x27EOF\x27\nprintf x | grep -q x\nEOF\n")')"

run_case "no-reader-leaves-a-pipe-early: grep -c reads to the end of a pipe" pass \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\nprintf x | grep -c x >/dev/null\n")')"

run_case "no-reader-leaves-a-pipe-early: a here-string has no pipe to leave" pass \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\ngrep -q x <<<x\n")')"

run_case "no-reader-leaves-a-pipe-early: a substitution in quotes reads through the pipe" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\nx=\"$(printf y | grep -m1 y)\"\n")')" \
	'scripts/lock-satisfies-pyproject.sh:2 pipes into `grep -m1`'

run_case "no-reader-leaves-a-pipe-early: a long option leaves as early as a short one" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/lock-satisfies-pyproject.sh", "#!/usr/bin/env bash\n", "#!/usr/bin/env bash\nprintf y | grep --quiet y\n")')" \
	'scripts/lock-satisfies-pyproject.sh:2 pipes into `grep --quiet`'

run_case "no-reader-leaves-a-pipe-early: a quote left open loses the reader its place" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 's = open("scripts/lock-satisfies-pyproject.sh").read()
open("scripts/lock-satisfies-pyproject.sh", "w").write(s + "echo \"open\n")')" \
	'lost its place'

run_case "no-reader-leaves-a-pipe-early: the reader stops knowing -q" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "if ch in \"qmlL\":", "if ch in \"mlL\":")')" \
	'the reader missed'

run_case "no-reader-leaves-a-pipe-early: the reader stops reporting what it finds" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "found.append((m.start(), flag))", "pass")')" \
	'the reader missed'

run_case "no-reader-leaves-a-pipe-early: the reader starts reading quoted text" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "blank(i, end + 1)", "pass")')" \
	'the reader flagged'

run_case "no-reader-leaves-a-pipe-early: the control writes less than a pipe holds" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "WRITER = \"seq 1 400000\"", "WRITER = \"seq 1 3\"")')" \
	'it must fail every time'

run_case "no-reader-leaves-a-pipe-early: no pipe is read" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "pipes += len(PIPE.findall(masked))", "pipes += 0")')" \
	'measured NOTHING'

run_case "no-reader-leaves-a-pipe-early: no shell file is read" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "if path.endswith(\".sh\") or path.startswith(\".githooks/\") or (first.startswith(\"#!\") and \"bash\" in first):", "if False:")')" \
	'measured NOTHING'

run_case "no-reader-leaves-a-pipe-early: no workflow step is read" fail \
	'./scripts/no-reader-leaves-a-pipe-early.sh' \
	"$(py 'edit("scripts/no-reader-leaves-a-pipe-early.sh", "elif path.startswith(\".github/workflows/\") and", "elif path.startswith(\".github/flows/\") and")')" \
	'measured NOTHING'

# Invariant 3. The chain hash is sha256 over RFC 8785 bytes, and the Go side
# computes the same bytes with gowebpki/jcs. The faults are the two ways a
# hand-rolled canonical form gets in (inside canonicalize, or by hashing
# json.dumps output directly) and the shape of one anywhere else; the non-fault
# is sort_keys alone, which store.py already uses for storage nobody hashes.

run_case "canonical-json-is-delegated: canonicalize hand-rolls the canonical form" fail \
	'./scripts/canonical-json-is-delegated.sh' \
	"$(py 'edit("verdryx/events.py", "    return rfc8785.dumps(copy)", "    return json.dumps(copy, sort_keys=True, separators=(\",\", \":\")).encode()")')" \
	"does not return rfc8785.dumps"

run_case "canonical-json-is-delegated: the chain hash skips canonicalize" fail \
	'./scripts/canonical-json-is-delegated.sh' \
	"$(py 'edit("verdryx/events.py", "    digest = hashlib.sha256(canonicalize(envelope)).hexdigest()", "    digest = hashlib.sha256(json.dumps(envelope).encode()).hexdigest()")')" \
	"hashes something other than"

run_case "canonical-json-is-delegated: a canonical-looking dumps elsewhere" fail \
	'./scripts/canonical-json-is-delegated.sh' \
	"$(py 'edit("verdryx/store.py", "json.dumps(f.detail, sort_keys=True),", "json.dumps(f.detail, sort_keys=True, separators=(\",\", \":\")),")')" \
	"hand-rolled canonical form"

run_case "canonical-json-is-delegated: sort_keys alone, for storage" pass \
	'./scripts/canonical-json-is-delegated.sh' \
	"$(py 'edit("verdryx/models.py", "json.dumps(self.to_dict(), indent=2)", "json.dumps(self.to_dict(), indent=2, sort_keys=True)")')"

run_case "canonical-json-is-delegated: canonicalize taken away entirely" fail \
	'./scripts/canonical-json-is-delegated.sh' \
	"$(py 'edit("verdryx/events.py", "def canonicalize(", "def canonical_form(")')" \
	"measured nothing"

# Invariant 4, the half text can hold: no Parquet or Arrow write in verdryx/.
# A comment naming a writer is not a write, and the reader taken away leaves
# nothing to hold to reading. Every read_table call goes, not the first only:
# costper.py has two readers since model-swaps, and taking one away left the
# other holding the gate green.

run_case "traces-are-read-not-written: verdryx writes a Parquet file" fail \
	'./scripts/traces-are-read-not-written.sh' \
	"$(py 'edit("verdryx/costper.py", "        table = pq.read_table(file_path)\n", "        table = pq.read_table(file_path)\n        pq.write_table(table, file_path)\n")')" \
	"writes trace data"

run_case "traces-are-read-not-written: a comment names a writer" pass \
	'./scripts/traces-are-read-not-written.sh' \
	"$(py 'edit("verdryx/costper.py", "_PARQUET_SUFFIXES = {", "# pq.write_table(table, path) is the producer\x27s job, not ours.\n_PARQUET_SUFFIXES = {")')"

run_case "traces-are-read-not-written: the reader taken away entirely" fail \
	'./scripts/traces-are-read-not-written.sh' \
	"$(py 'p = "verdryx/costper.py"; s = open(p).read(); assert "pq.read_table(" in s, "pattern not found in " + p; open(p, "w").write(s.replace("pq.read_table(", "pq.read_pandas("))')" \
	"measured nothing"

# The LLM judge's score is read from one declared line (features/
# judge-score-format.feature). The gate is the suite's own tests, so each case
# puts one piece of the old behaviour back and requires the named test to go
# red: the first number in the reply taken as the score, an out-of-range
# adapter value clamped, a refusal no longer counted apart, and Welch's t
# allowed to decide a drift verdict. The non-fault rewords a refusal message,
# which no test pins beyond its reason.

run_case "judge-score: the first number in the reply is the score again" fail \
	'python3 -m pytest -q -p no:cacheprovider tests/test_judge_score.py' \
	"$(py 'edit("verdryx/graders.py", "    stripped = text.strip()\n    if not stripped:\n        raise JudgeScoreRefused(", "    _first = re.search(r\"-?[0-9]+(?:[.][0-9]+)?\", text)\n    if _first:\n        return min(max(float(_first.group()), 0.0), 1.0)\n    stripped = text.strip()\n    if not stripped:\n        raise JudgeScoreRefused(")')" \
	"test_a_reply_that_leads_with_a_count_is_refused_not_read_as_its_first_number"

run_case "judge-score: an adapter value outside zero to one is clamped again" fail \
	'python3 -m pytest -q -p no:cacheprovider tests/test_judge_score.py' \
	"$(py 'edit("verdryx/graders.py", "        if not 0.0 <= value <= 1.0:\n            raise JudgeUnanswered(case.id, \"judge_score_out_of_range\")\n", "        value = min(max(value, 0.0), 1.0)\n")')" \
	"test_an_adapter_value_outside_zero_one_is_refused"

run_case "judge-score: a refused reply is no longer counted apart" fail \
	'python3 -m pytest -q -p no:cacheprovider tests/test_judge_score.py' \
	"$(py 'edit("verdryx/cli.py", "        except GradeUnanswered as e:", "        except TypryxError as e:")')" \
	"test_a_refused_judge_reply_is_counted_apart_and_never_scored"

run_case "judge-score: a refusal message reworded" pass \
	'python3 -m pytest -q -p no:cacheprovider tests/test_judge_score.py' \
	"$(py 'edit("verdryx/graders.py", "\"the judge replied with nothing\"", "\"the reply held only whitespace\"")')"

run_case "drift: Welch's t decides a verdict" fail \
	'python3 -m pytest -q -p no:cacheprovider tests/test_drift.py' \
	"$(py 'edit("verdryx/drift.py", "        if ci_high < 0:\n", "        if ci_high < 0 or (t_statistic is not None and t_statistic < -2):\n")')" \
	"test_the_t_statistic_never_decides_the_verdict"

echo
if [ -n "$(git status --porcelain)" ]; then
	printf 'FAIL: this script left the tree dirty, so it cannot be trusted about anything above\n'
	git status --porcelain | head -5
	exit 1
fi

# --- ./scripts/coverage-floor.sh -------------------------------------------
# The coverage floor reads a report the toolchain wrote, so its cases plant
# reports in a scratch directory instead of mutating a tracked file: one per
# format the gate reads (go, rust, python, js), each below the floor (must
# fail), above it (must pass), and with nothing in it (must say MEASURED
# NOTHING). Then the ratchet: a floor that went down must fail, one that rose
# must pass, and no floor file at all is MEASURED NOTHING.
cov_dir="$(mktemp -d)"
cov_failures=0
cov_case() { # name, expect (fail|pass|nothing), command...
	local name="$1" expect="$2" out rc ok=0 said=0
	shift 2
	cases=$((cases + 1))
	if out="$("$@" 2>&1)"; then rc=0; else rc=$?; fi
	if grep -q 'MEASURED NOTHING' <<<"$out"; then said=1; fi
	case "$expect" in
	fail) if [ "$rc" -ne 0 ] && [ "$said" -eq 0 ]; then ok=1; fi ;;
	pass) if [ "$rc" -eq 0 ]; then ok=1; fi ;;
	nothing) if [ "$rc" -ne 0 ] && [ "$said" -eq 1 ]; then ok=1; fi ;;
	esac
	if [ "$ok" -eq 1 ]; then
		printf 'ok    coverage-floor: %s\n' "$name"
	else
		printf 'FAIL  coverage-floor: %s (expected %s, exit %s)\n' "$name" "$expect" "$rc"
		printf '%s\n' "$out" | sed 's/^/      /'
		cov_failures=$((cov_failures + 1))
	fi
}
printf '50\n' >"$cov_dir/floor"
printf 'a.go:1:\tF\t40.0%%\ntotal:\t(statements)\t40.0%%\n' >"$cov_dir/go-low"
printf 'a.go:1:\tF\t60.0%%\ntotal:\t(statements)\t60.0%%\n' >"$cov_dir/go-high"
printf 'total:\t(statements)\t0.0%%\n' >"$cov_dir/go-empty"
printf '{"data":[{"totals":{"lines":{"count":10,"covered":4,"percent":40.0}}}]}' >"$cov_dir/rust-low"
printf '{"data":[{"totals":{"lines":{"count":10,"covered":6,"percent":60.0}}}]}' >"$cov_dir/rust-high"
printf '{"data":[{"totals":{"lines":{"count":0,"covered":0,"percent":0}}}]}' >"$cov_dir/rust-empty"
printf '{"totals":{"num_statements":10,"percent_covered":40.0}}' >"$cov_dir/py-low"
printf '{"totals":{"num_statements":10,"percent_covered":60.0}}' >"$cov_dir/py-high"
printf '{"totals":{"num_statements":0,"percent_covered":100.0}}' >"$cov_dir/py-empty"
printf '{"total":{"lines":{"total":10,"covered":4,"pct":40}}}' >"$cov_dir/js-low"
printf '{"total":{"lines":{"total":10,"covered":6,"pct":60}}}' >"$cov_dir/js-high"
printf '{"total":{"lines":{"total":0,"covered":0,"pct":100}}}' >"$cov_dir/js-empty"
for f in go rust py js; do
	cov_case "$f below the floor" fail ./scripts/coverage-floor.sh check "$cov_dir/$f-low" "$cov_dir/floor"
	cov_case "$f above the floor" pass ./scripts/coverage-floor.sh check "$cov_dir/$f-high" "$cov_dir/floor"
	cov_case "$f counting nothing" nothing ./scripts/coverage-floor.sh check "$cov_dir/$f-empty" "$cov_dir/floor"
done
cov_case "no report at all" nothing ./scripts/coverage-floor.sh check "$cov_dir/absent" "$cov_dir/floor"
printf 'not a report\n' >"$cov_dir/garbage"
cov_case "a file that is not a report" nothing ./scripts/coverage-floor.sh check "$cov_dir/garbage" "$cov_dir/floor"
cov_case "no floor recorded" nothing ./scripts/coverage-floor.sh check "$cov_dir/go-high" "$cov_dir/absent"
printf '49.5\n' >"$cov_dir/lower"
printf '# comment\n51\n' >"$cov_dir/higher"
cov_case "ratchet: floor went down" fail ./scripts/coverage-floor.sh ratchet "$cov_dir/floor" "$cov_dir/lower"
cov_case "ratchet: floor rose" pass ./scripts/coverage-floor.sh ratchet "$cov_dir/floor" "$cov_dir/higher"
cov_case "ratchet: no floor file" nothing ./scripts/coverage-floor.sh ratchet "$cov_dir/floor" "$cov_dir/absent"
# The floor this repository actually records must be one the gate can read.
cov_case "the recorded floor parses" pass ./scripts/coverage-floor.sh ratchet "$cov_dir/absent" "${COVERAGE_FLOOR_FILE:-.coverage-floor}"
rm -rf "$cov_dir"
if [ "$cov_failures" -gt 0 ]; then
	if [ -n "${failures+x}" ]; then
		failures=$((failures + cov_failures))
	else
		echo "TOOTHLESS: coverage-floor, $cov_failures case(s) above" >&2
		exit 1
	fi
fi
# ---------------------------------------------------------------------------

if [ "$failures" -gt 0 ]; then
	printf '%d of %d cases failed.\n' "$failures" "$cases"
	printf 'A gate that has quietly stopped catching anything looks exactly like a gate\n'
	printf 'with nothing to catch, and stays that way until the fault it guards ships.\n'
	exit 1
fi

printf 'OK: %d cases. Every gate fails on its own fault, passes on a non-fault,\n' "$cases"
printf '    and refuses to report success when it measured nothing.\n'
