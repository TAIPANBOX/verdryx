"""verdryx reduces tokenfuse's shared trace to tokenfuse's own figures.

`tests/parity/` holds byte-for-byte copies of the data set tokenfuse publishes;
`SOURCE` names the commit and the sha256 of each file. The comparison is on
`calls.parquet`, the gateway's own writer's output, never on the NDJSON, which
verdryx takes for records already reduced.

pyarrow is imported without `importorskip` on purpose: this test must fail, not
skip, on a machine that lacks the `traces` extra, so it cannot pass in CI by
not running.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from verdryx.cli import main
from verdryx.costper import outcome_rows, read_parquet_runs, read_served_models

_PARITY = Path(__file__).parent / "parity"
_CALLS = _PARITY / "calls.parquet"


def _expected() -> list[dict]:
    return json.loads((_PARITY / "expected.json").read_text(encoding="utf-8"))


def test_the_copies_are_the_bytes_source_names() -> None:
    lines = (_PARITY / "SOURCE").read_text(encoding="utf-8").splitlines()
    fields = [line.split(": ", 1) for line in lines if ": " in line and not line.startswith("#")]
    commit = [v for k, v in fields if k == "commit"]
    assert len(commit) == 1 and len(commit[0]) == 40
    hashes = dict(reversed(v.split()) for k, v in fields if k == "sha256")
    assert sorted(hashes) == sorted(p.name for p in _PARITY.iterdir() if p.name != "SOURCE")
    for name, digest in hashes.items():
        assert hashlib.sha256((_PARITY / name).read_bytes()).hexdigest() == digest, name


def test_the_shared_trace_reduces_to_tokenfuses_figures() -> None:
    rows = outcome_rows(_CALLS)
    assert [{k: v for k, v in r.items() if k != "mean_cost_microusd"} for r in rows] == _expected()
    for row in rows:
        assert type(row["total_cost_microusd"]) is int
        assert row["mean_cost_microusd"] == row["total_cost_microusd"] // row["runs"]


def test_a_blocked_rows_label_counts_and_its_cost_does_not() -> None:
    (run,) = [r for r in read_parquet_runs(_CALLS) if r["run_id"] == "run-ends-blocked"]
    assert (run["outcome"], run["cost_microusd"], run["blocked_calls"]) == ("abandoned", 410007, 1)


def test_a_guardrail_row_is_spend_and_not_a_call() -> None:
    (run,) = [r for r in read_parquet_runs(_CALLS) if r["run_id"] == "run-guardrail"]
    assert (run["cost_microusd"], run["calls"]) == (3333 + 750, 1)


def test_a_guardrail_row_is_not_a_served_call() -> None:
    rows = pq.read_table(_CALLS).to_pylist()
    guardrail = sum(r["decision"].startswith("guardrail") for r in rows)
    assert guardrail == 1
    assert len(read_served_models(_CALLS)) == len(rows) - guardrail


def test_the_label_is_that_of_the_highest_step() -> None:
    runs = {r["run_id"]: r["outcome"] for r in read_parquet_runs(_CALLS)}
    # step 3 is written first and is the earliest in time order of the three
    assert runs["run-out-of-order"] == "case_resolved"


def test_cost_per_correct_json_prints_the_rows(capsys) -> None:
    main(["cost-per-correct", "--input", str(_CALLS), "--json"])
    assert json.loads(capsys.readouterr().out) == outcome_rows(_CALLS)


def test_cost_per_correct_json_reads_a_trace_directory(capsys) -> None:
    main(["cost-per-correct", "--traces", str(_PARITY), "--json"])
    printed = json.loads(capsys.readouterr().out)
    assert [(r["outcome"], r["runs"], r["total_cost_microusd"]) for r in printed] == [
        (r["outcome"], r["runs"], r["total_cost_microusd"]) for r in _expected()
    ]


def _trace(tmp_path: Path, rows: list[tuple]) -> Path:
    names = ("run_id", "step", "decision", "cost_microusd", "outcome")
    path = tmp_path / "calls.parquet"
    pq.write_table(pa.table({n: [r[i] for r in rows] for i, n in enumerate(names)}), path)
    return path


@pytest.mark.parametrize("decision", ["guardrail", "guardrail_intervened", "guardrail_estimated"])
def test_every_cost_only_decision_is_spend_and_not_a_call(tmp_path, decision: str) -> None:
    path = _trace(tmp_path, [("r", 1, "allow", 10, "done"), ("r", 1, decision, 7, "done")])
    (row,) = outcome_rows(path)
    assert (row["total_cost_microusd"], row["calls"], row["blocked_calls"]) == (17, 1, 0)


def test_a_policy_refusal_is_not_one_of_the_blocked_calls(tmp_path) -> None:
    path = _trace(tmp_path, [("r", 1, "wardryx_deny", 0, "done")])
    (row,) = outcome_rows(path)
    assert (row["calls"], row["blocked_calls"]) == (1, 0)


def test_a_total_from_a_trace_never_passes_through_a_float(tmp_path) -> None:
    big = 2**53 + 1  # the first integer a float cannot hold
    path = _trace(tmp_path, [("r", 1, "allow", big, "done"), ("r", 2, "allow", big, "done")])
    (row,) = outcome_rows(path)
    assert row["total_cost_microusd"] == 2 * big


def test_a_total_from_records_is_rounded_once_not_per_record(tmp_path) -> None:
    path = tmp_path / "runs.ndjson"
    path.write_text('{"outcome": "done", "cost_usd": 0.0000004}\n' * 3, encoding="utf-8")
    (row,) = outcome_rows(path)
    assert (row["runs"], row["total_cost_microusd"]) == (3, 1)


def test_records_carry_no_call_counts_and_no_label_is_null(tmp_path) -> None:
    path = tmp_path / "runs.csv"
    path.write_text("outcome,cost_usd\n,0.10\n(untagged),0.20\ndone,1.5\n", encoding="utf-8")
    assert outcome_rows(path) == [
        {
            "outcome": "done",
            "runs": 1,
            "total_cost_microusd": 1_500_000,
            "mean_cost_microusd": 1_500_000,
            "calls": None,
            "blocked_calls": None,
        },
        {
            "outcome": None,
            "runs": 2,
            "total_cost_microusd": 300_000,
            "mean_cost_microusd": 150_000,
            "calls": None,
            "blocked_calls": None,
        },
    ]


@pytest.mark.parametrize("cost", ["nan", "inf", "much", ""])
def test_a_cost_that_is_no_amount_is_refused(tmp_path, cost: str) -> None:
    path = tmp_path / "runs.csv"
    path.write_text(f"outcome,cost_usd\ndone,{cost}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cost_usd"):
        outcome_rows(path)


def test_a_label_spelled_untagged_in_a_trace_is_its_own_row(tmp_path) -> None:
    path = _trace(tmp_path, [("a", 1, "allow", 1, "(untagged)"), ("b", 1, "allow", 2, "")])
    assert [(r["outcome"], r["total_cost_microusd"]) for r in outcome_rows(path)] == [
        ("(untagged)", 1),
        (None, 2),
    ]
