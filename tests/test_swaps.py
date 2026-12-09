"""verdryx notices when the model serving an agent changed after its last eval.

J7 of the 2026-12-09 cloud-runs plan: a router, a model table or a provider can
move an agent's traffic to another model, and the graded set that proved the
old model good enough is then a measurement of something no longer running.
tokenfuse writes the model it actually sent each call to (`model`, after its
router rewrote the request) into its trace. `verdryx model-swaps` reads that,
says for each agent which models served it and from when, and, against the
eval store, whether a model began serving it after its last eval: then the
graded set is due again.

It reports and does not rerun. A rerun calls the model under evaluation, which
is priced, and a priced call is never made by default (invariant 5); the
report prints the command an operator runs.

The trace carries no route column, so the subject is the agent (or the key),
not a route name invented here (invariant 4).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from verdryx.cli import main
from verdryx.costper import read_served_models
from verdryx.models import EvalRun, Score
from verdryx.store import Store
from verdryx.swaps import ServedCall, detect_swaps, rerun_checks

T0 = int(datetime(2026, 12, 1, tzinfo=UTC).timestamp() * 1000)
HOUR = 3_600_000


def _call(model: str, hour: int, agent: str = "agent://acme/support", **kw: object) -> ServedCall:
    return ServedCall(
        ts_millis=T0 + hour * HOUR,
        model=model,
        agent_id=agent,
        key_id=str(kw.get("key_id", "")),
        decision=str(kw.get("decision", "allowed")),
    )


def _run(run_id: str, model: str, hour: int, agent: str = "agent://acme/support") -> EvalRun:
    started = datetime.fromtimestamp((T0 + hour * HOUR) / 1000, tz=UTC)
    return EvalRun(
        id=run_id,
        model=model,
        started_at=started,
        finished_at=started,
        scores=[Score(case_id="c1", value=0.9)],
        agent_id=agent,
    )


# ------------------------------------------------------------------
# Which models served an agent, and from when
# ------------------------------------------------------------------


def test_one_model_throughout_is_no_swap() -> None:
    report = detect_swaps([_call("claude-haiku-4-5", h) for h in range(6)])
    [subject] = report.subjects
    assert subject.subject == "agent://acme/support"
    assert subject.measured
    assert not subject.swapped
    [served] = subject.models
    assert served.model == "claude-haiku-4-5"
    assert served.calls == 6


def test_two_models_mixed_throughout_is_a_mix_not_a_swap() -> None:
    # A router splitting traffic A, B, A, B: neither model began or stopped.
    calls = [_call("model-a" if h % 2 == 0 else "model-b", h) for h in range(12)]
    [subject] = detect_swaps(calls).subjects
    assert subject.measured
    assert not subject.swapped
    assert subject.new_models == []
    assert subject.gone_models == []


def test_a_mixed_agent_evaluated_on_one_of_its_models_is_not_due() -> None:
    calls = [_call("model-a" if h % 2 == 0 else "model-b", h) for h in range(2, 14)]
    [check] = rerun_checks(detect_swaps(calls), [_run("r1", "model-a", 0)])
    assert not check.due


def test_too_few_calls_to_tell_a_change_from_a_mix_is_unmeasured() -> None:
    calls = [_call("m1", 0), _call("m1", 1), _call("m2", 2), _call("m2", 3)]
    [subject] = detect_swaps(calls).subjects
    assert not subject.measured
    assert not subject.swapped
    [check] = rerun_checks(detect_swaps(calls), [_run("r1", "m1", 0)])
    assert not check.due
    assert "too few" in check.reasons[0]


def test_the_evaluated_model_whose_first_traced_call_follows_the_eval_is_not_new() -> None:
    # The eval ran before the window's first call; the model it measured is
    # the only one serving. That is the usual order, never a reason to rerun.
    calls = [_call("claude-haiku-4-5", h) for h in range(2, 10)]
    [check] = rerun_checks(detect_swaps(calls), [_run("r1", "claude-haiku-4-5", 0)])
    assert not check.due


def test_a_call_with_no_model_is_counted_and_names_no_model() -> None:
    calls = [_call("m1", h) for h in range(6)] + [_call("", 7)]
    report = detect_swaps(calls)
    assert report.unnamed_calls == 1
    [subject] = report.subjects
    assert [m.model for m in subject.models] == ["m1"]
    [check] = rerun_checks(report, [_run("r1", "m1", 0)])
    assert not check.due


def test_a_model_that_replaced_another_is_a_swap_with_its_first_hour() -> None:
    calls = [_call("claude-haiku-4-5", h) for h in range(3)]
    calls += [_call("nova-2-lite", h) for h in range(3, 6)]
    report = detect_swaps(calls)
    [subject] = report.subjects
    assert subject.swapped
    assert [m.model for m in subject.new_models] == ["nova-2-lite"]
    assert subject.new_models[0].first_seen_ms == T0 + 3 * HOUR
    assert [m.model for m in subject.gone_models] == ["claude-haiku-4-5"]
    assert subject.gone_models[0].last_seen_ms == T0 + 2 * HOUR


def test_calls_out_of_order_in_the_file_are_ordered_by_time() -> None:
    calls = [_call("nova-2-lite", h) for h in (5, 3, 4)]
    calls += [_call("claude-haiku-4-5", h) for h in (2, 0, 1)]
    [subject] = detect_swaps(calls).subjects
    assert [m.model for m in subject.new_models] == ["nova-2-lite"]
    assert subject.new_models[0].first_seen_ms == T0 + 3 * HOUR


def test_a_refused_call_served_no_model_and_is_counted_apart() -> None:
    # A call the breaker or the policy plane refused never reached a model:
    # its `model` is what was asked for, not what served.
    calls = [_call("claude-haiku-4-5", h) for h in range(6)]
    calls.append(_call("claude-opus-5-5", 4, decision="budget_exceeded"))
    calls.append(_call("claude-opus-5-5", 5, decision="wardryx_hold"))
    report = detect_swaps(calls)
    [subject] = report.subjects
    assert not subject.swapped
    assert report.refused_calls == 2


def test_a_call_nobody_can_attribute_is_counted_never_bucketed() -> None:
    calls = [_call("claude-haiku-4-5", h) for h in range(6)] + [_call("nova-2-lite", 1, agent="")]
    report = detect_swaps(calls)
    assert [s.subject for s in report.subjects] == ["agent://acme/support"]
    assert report.unattributed_calls == 1


def test_subjects_can_be_keys_instead_of_agents() -> None:
    calls = [_call("m1", 0, key_id="k-1"), _call("m2", 1, key_id="k-2")]
    report = detect_swaps(calls, by="key_id")
    assert sorted(s.subject for s in report.subjects) == ["k-1", "k-2"]


def test_an_unknown_subject_field_is_refused() -> None:
    with pytest.raises(ValueError, match="agent_id or key_id"):
        detect_swaps([], by="route")


def test_no_calls_at_all_measures_nothing_and_says_so() -> None:
    report = detect_swaps([])
    assert report.subjects == []
    assert report.calls_read == 0


# ------------------------------------------------------------------
# Against the eval store: is the graded set due again?
# ------------------------------------------------------------------


def test_a_model_that_began_serving_after_the_last_eval_makes_the_eval_due() -> None:
    calls = [_call("claude-haiku-4-5", h) for h in range(3)]
    calls += [_call("nova-2-lite", h) for h in range(5, 8)]
    report = detect_swaps(calls)
    [check] = rerun_checks(report, [_run("r-old", "claude-haiku-4-5", 1)])
    assert check.due
    assert check.last_run_id == "r-old"
    assert check.new_models == ["nova-2-lite"]
    assert any("nova-2-lite" in reason and "after" in reason for reason in check.reasons)


def test_an_eval_taken_after_the_swap_is_not_due() -> None:
    calls = [_call("claude-haiku-4-5", h) for h in range(3)]
    calls += [_call("nova-2-lite", h) for h in range(5, 8)]
    report = detect_swaps(calls)
    [check] = rerun_checks(
        report, [_run("r-old", "claude-haiku-4-5", 1), _run("r-new", "nova-2-lite", 6)]
    )
    assert check.last_run_id == "r-new"
    assert not check.due


def test_the_evaluated_model_that_stopped_serving_makes_the_eval_due() -> None:
    # The eval came after the new model appeared, but evaluated the old one,
    # which no longer serves the agent at all.
    calls = [_call("claude-haiku-4-5", h) for h in range(3)]
    calls += [_call("nova-2-lite", h) for h in range(2, 8)]
    report = detect_swaps(calls)
    [check] = rerun_checks(report, [_run("r1", "claude-haiku-4-5", 4)])
    assert check.due
    assert any("claude-haiku-4-5" in reason and "stopped" in reason for reason in check.reasons)


def test_an_agent_never_evaluated_is_named_as_such_not_as_due_or_fine() -> None:
    report = detect_swaps([_call("m1", 0), _call("m2", 1)])
    [check] = rerun_checks(report, [])
    assert check.last_run_id is None
    assert not check.due
    assert check.reasons == ["no eval run of this agent in the store"]


def test_a_run_of_another_agent_is_not_this_agents_eval() -> None:
    report = detect_swaps([_call("m1", 0), _call("m2", 3)])
    [check] = rerun_checks(report, [_run("r-other", "m1", 1, agent="agent://acme/billing")])
    assert check.last_run_id is None


def test_rerun_checks_need_agent_subjects() -> None:
    report = detect_swaps([_call("m1", 0, key_id="k-1")], by="key_id")
    with pytest.raises(ValueError, match="agent_id"):
        rerun_checks(report, [])


# ------------------------------------------------------------------
# Reading tokenfuse's trace
# ------------------------------------------------------------------


def _write_trace(pa, pq, path: Path, rows: list[dict[str, object]]) -> None:
    columns = {name: [r[name] for r in rows] for name in rows[0]}
    pq.write_table(pa.table(columns), path)


def test_read_served_models_reads_tokenfuses_columns(tmp_path, pyarrow_and_parquet) -> None:
    pa, pq = pyarrow_and_parquet
    _write_trace(
        pa,
        pq,
        tmp_path / "calls-00000001.parquet",
        [
            {
                "ts_millis": T0,
                "run_id": "r",
                "model": "claude-haiku-4-5",
                "decision": "allowed",
                "agent_id": "agent://acme/support",
                "key_id": "k-1",
            },
            {
                "ts_millis": T0 + HOUR,
                "run_id": "r",
                "model": "nova-2-lite",
                "decision": "budget_exceeded",
                "agent_id": "agent://acme/support",
                "key_id": "k-1",
            },
        ],
    )
    calls = read_served_models(tmp_path)
    assert calls == [
        ServedCall(T0, "claude-haiku-4-5", "agent://acme/support", "k-1", "allowed"),
        ServedCall(T0 + HOUR, "nova-2-lite", "agent://acme/support", "k-1", "budget_exceeded"),
    ]


def test_a_trace_without_a_model_column_is_refused(tmp_path, pyarrow_and_parquet) -> None:
    # Without `model` there is nothing to compare, and "no swap" would be a
    # verdict over data that was never there.
    pa, pq = pyarrow_and_parquet
    _write_trace(pa, pq, tmp_path / "t.parquet", [{"ts_millis": T0, "agent_id": "a"}])
    with pytest.raises(ValueError, match="model"):
        read_served_models(tmp_path / "t.parquet")


def test_a_row_with_no_time_is_counted_and_left_out(tmp_path, pyarrow_and_parquet) -> None:
    pa, pq = pyarrow_and_parquet
    _write_trace(
        pa,
        pq,
        tmp_path / "t.parquet",
        [
            {"ts_millis": T0, "model": "m1", "agent_id": "a"},
            {"ts_millis": None, "model": "m2", "agent_id": "a"},
        ],
    )
    calls = read_served_models(tmp_path / "t.parquet")
    report = detect_swaps(calls)
    assert report.untimed_calls == 1
    [subject] = report.subjects
    assert [m.model for m in subject.models] == ["m1"]


# ------------------------------------------------------------------
# The command
# ------------------------------------------------------------------


def _swapped_trace(pa, pq, directory: Path) -> None:
    rows = [
        {
            "ts_millis": T0 + h * HOUR,
            "model": "claude-haiku-4-5" if h < 3 else "nova-2-lite",
            "decision": "allowed",
            "agent_id": "agent://acme/support",
            "key_id": "k-1",
        }
        for h in range(6)
    ]
    _write_trace(pa, pq, directory / "calls-00000001.parquet", rows)


def test_model_swaps_command_reports_the_swap_and_the_eval_due(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    pa, pq = pyarrow_and_parquet
    _swapped_trace(pa, pq, tmp_path)
    db = tmp_path / "s.db"
    with Store.open(db) as store:
        store.save_run(_run("r-old", "claude-haiku-4-5", 1))
    main(["model-swaps", "--traces", str(tmp_path), "--db", str(db)])
    out = capsys.readouterr().out
    assert "agent://acme/support" in out
    assert "nova-2-lite" in out
    assert "new since 2026-12-01T03:00:00Z" in out
    assert "eval due: r-old evaluated claude-haiku-4-5" in out
    assert "verdryx eval <evalset> --model nova-2-lite --agent-id agent://acme/support" in out


def test_model_swaps_command_json_is_the_same_facts(tmp_path, pyarrow_and_parquet, capsys) -> None:
    pa, pq = pyarrow_and_parquet
    _swapped_trace(pa, pq, tmp_path)
    db = tmp_path / "s.db"
    with Store.open(db) as store:
        store.save_run(_run("r-old", "claude-haiku-4-5", 1))
    main(["model-swaps", "--traces", str(tmp_path), "--db", str(db), "--json"])
    data = json.loads(capsys.readouterr().out)
    [subject] = data["subjects"]
    assert subject["subject"] == "agent://acme/support"
    assert subject["swapped"] is True
    assert [m["model"] for m in subject["new_models"]] == ["nova-2-lite"]
    [check] = data["reruns"]
    assert check["due"] is True
    assert check["last_run_id"] == "r-old"
    assert data["calls_read"] == 6


def test_model_swaps_without_a_store_reports_swaps_and_no_rerun_verdict(
    tmp_path, pyarrow_and_parquet, capsys, monkeypatch
) -> None:
    monkeypatch.delenv("VERDRYX_DB", raising=False)
    pa, pq = pyarrow_and_parquet
    _swapped_trace(pa, pq, tmp_path)
    main(["model-swaps", "--traces", str(tmp_path), "--no-store"])
    out = capsys.readouterr().out
    assert "nova-2-lite" in out
    assert "eval due" not in out


def test_model_swaps_over_an_empty_directory_says_it_read_nothing(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    with pytest.raises(SystemExit):
        main(["model-swaps", "--traces", str(tmp_path), "--no-store"])
    assert "no Parquet trace" in capsys.readouterr().err


def test_a_hostile_model_name_cannot_inject_into_the_printed_command_or_the_terminal(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    # The model is whatever the agent put in its request body, and the report
    # prints a command meant to be copied into a shell. A name carrying a
    # command separator or a terminal escape must come out inert.
    pa, pq = pyarrow_and_parquet
    hostile = "nova; touch /tmp/pwned \x1b[2J"
    rows = [
        {"ts_millis": T0 + h * HOUR, "model": "m-old" if h < 3 else hostile, "agent_id": "a1"}
        for h in range(6)
    ]
    _write_trace(pa, pq, tmp_path / "t.parquet", rows)
    db = tmp_path / "s.db"
    with Store.open(db) as store:
        store.save_run(_run("r-old", "m-old", 1, agent="a1"))
    main(["model-swaps", "--traces", str(tmp_path / "t.parquet"), "--db", str(db)])
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "--model 'nova; touch /tmp/pwned \\x1b[2J' --agent-id a1" in out


def test_model_swaps_by_key_reports_keys_and_compares_no_eval(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    pa, pq = pyarrow_and_parquet
    _swapped_trace(pa, pq, tmp_path)
    main(
        ["model-swaps", "--traces", str(tmp_path), "--by", "key_id", "--db", str(tmp_path / "s.db")]
    )
    out = capsys.readouterr().out
    assert "k-1  (model changed)" in out
    assert "eval store not compared: eval runs are attributed by agent_id" in out
    assert not (tmp_path / "s.db").exists()


def test_model_swaps_with_no_store_file_says_so_and_creates_none(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    pa, pq = pyarrow_and_parquet
    _swapped_trace(pa, pq, tmp_path)
    db = tmp_path / "missing.db"
    main(["model-swaps", "--traces", str(tmp_path), "--db", str(db)])
    out = capsys.readouterr().out
    assert f"no eval store at {db}: nothing to compare against" in out
    assert not db.exists()


def test_model_swaps_with_only_refused_calls_says_nothing_was_compared(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    pa, pq = pyarrow_and_parquet
    _write_trace(
        pa,
        pq,
        tmp_path / "t.parquet",
        [{"ts_millis": T0, "model": "m", "agent_id": "a", "decision": "wardryx_deny"}],
    )
    main(["model-swaps", "--traces", str(tmp_path / "t.parquet"), "--no-store"])
    out = capsys.readouterr().out
    assert "refused (served no model): 1" in out
    assert "no served call carried a subject: nothing to compare" in out


def test_model_swaps_on_a_trace_with_no_model_column_dies_naming_it(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    pa, pq = pyarrow_and_parquet
    _write_trace(pa, pq, tmp_path / "t.parquet", [{"ts_millis": T0, "agent_id": "a"}])
    with pytest.raises(SystemExit):
        main(["model-swaps", "--traces", str(tmp_path / "t.parquet"), "--no-store"])
    assert "no 'model' column" in capsys.readouterr().err


def test_model_swaps_names_an_agent_whose_eval_is_current(
    tmp_path, pyarrow_and_parquet, capsys
) -> None:
    pa, pq = pyarrow_and_parquet
    _swapped_trace(pa, pq, tmp_path)
    db = tmp_path / "s.db"
    with Store.open(db) as store:
        store.save_run(_run("r-new", "nova-2-lite", 5))
    main(["model-swaps", "--traces", str(tmp_path), "--db", str(db)])
    out = capsys.readouterr().out
    assert "agent://acme/support: no model change since the last eval" in out
    assert "eval due" not in out
