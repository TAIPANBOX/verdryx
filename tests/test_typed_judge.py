"""A judged case can be graded by typryx's typed templates instead of a number in prose.

J7 of the 2026-12-09 cloud-runs plan: the graded set for the router comparison
needs a judge whose answer is a probability distribution over declared labels,
not a number fished out of text. typryx already answers that shape for two
templates, ``eval.outcome_met`` (yes or no) and ``eval.answer_quality`` (a level
from 0 to 3), and verdryx already asks typryx for ``typed`` cases. What was
missing, and is held here:

- one eval set can ask both templates, case by case (``typed_template``);
- a judged case goes to typryx's ``eval.answer_quality`` when the caller says
  ``--judge-via-typed`` beside ``--typed-url``, and to the LLM judge's one
  declared score line otherwise;
- every typed score keeps what typryx said about itself: which backend and
  model served it, which template and version asked, and the distribution, in
  the store and in the printout, so a later run can tell the model changed.

verdryx never chooses typryx's backend (stub, openai-logprobs or jev): that is
typryx's own configuration, and verdryx only records what it reports. No test
here reaches a paid model: typryx is the loopback fake from conftest.py.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from verdryx.cli import main, run_eval
from verdryx.graders import (
    LLMJudgeGrader,
    StubLLMAdapter,
    TypedGrader,
    TypryxClient,
    build_graders,
)
from verdryx.models import EvalCase, EvalSet, GraderKind
from verdryx.store import Store


def _score_answer(
    *,
    answer_id: str = "ans-q",
    levels: dict[str, float] | None = None,
    backend: str = "jev",
    model: str = "jev-1.14.0",
    template: str = "eval.answer_quality",
    version: str = "c953e7fb",
) -> dict[str, object]:
    probabilities = levels or {"0": 0.0, "1": 0.0, "2": 0.25, "3": 0.75}
    return {
        "answer_id": answer_id,
        "template": template,
        "template_version": version,
        "type": "score",
        "answer": 3,
        "probabilities": probabilities,
        "backend": backend,
        "model": model,
        "latency_ms": 5,
        "held_back_fields": 0,
        "cost_usd": 0.00002,
    }


def _noul_answer(
    *,
    answer_id: str = "ans-o",
    p_true: float = 0.9,
    backend: str = "jev",
    model: str = "jev-1.14.0",
) -> dict[str, object]:
    return {
        "answer_id": answer_id,
        "template": "eval.outcome_met",
        "template_version": "2d3ecbdc",
        "type": "noul",
        "answer": p_true,
        "probabilities": {"true": p_true, "false": 1 - p_true},
        "backend": backend,
        "model": model,
        "latency_ms": 4,
        "held_back_fields": 0,
    }


def _key_file(tmp_path: Path) -> Path:
    path = tmp_path / "typryx.key"
    path.write_text("k1")
    return path


# ------------------------------------------------------------------
# One eval set, both templates
# ------------------------------------------------------------------


def test_a_typed_case_asks_the_template_it_names(typryx_fake) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer())
    grader = TypedGrader(TypryxClient(typryx_fake.url, "k1"))
    case = EvalCase(
        id="q1",
        prompt="summarise the water cycle",
        grader=GraderKind.TYPED,
        typed_template="eval.answer_quality",
    )
    grader.grade(case, "evaporation, condensation, precipitation, collection")
    [ask] = typryx_fake.requests
    assert ask["body"]["template"] == "eval.answer_quality"


def test_a_typed_case_that_names_no_template_asks_the_clients_own(typryx_fake) -> None:
    typryx_fake.script("/v1/ask", 200, _noul_answer())
    grader = TypedGrader(TypryxClient(typryx_fake.url, "k1"))
    grader.grade(EvalCase(id="o1", prompt="t", grader=GraderKind.TYPED), "a")
    [ask] = typryx_fake.requests
    assert ask["body"]["template"] == "eval.outcome_met"


def test_typed_template_round_trips_through_an_eval_set_file(tmp_path) -> None:
    evalset = EvalSet(
        id="mixed",
        cases=[
            EvalCase(
                id="q1", prompt="p", grader=GraderKind.TYPED, typed_template="eval.answer_quality"
            ),
            EvalCase(id="o1", prompt="p", grader=GraderKind.TYPED),
        ],
    )
    path = tmp_path / "set.json"
    evalset.save(path)
    raw = json.loads(path.read_text())
    assert raw["cases"][0]["typed_template"] == "eval.answer_quality"
    assert "typed_template" not in raw["cases"][1]
    loaded = EvalSet.load(path)
    assert loaded.cases[0].typed_template == "eval.answer_quality"
    assert loaded.cases[1].typed_template is None


@pytest.mark.parametrize("bad", ["", "   ", 7, ["eval.answer_quality"]])
def test_a_typed_template_that_is_not_a_template_id_is_refused(bad: object) -> None:
    with pytest.raises(ValueError, match="typed_template"):
        EvalCase.from_dict({"id": "c", "prompt": "p", "grader": "typed", "typed_template": bad})


def test_a_typed_template_on_a_case_typryx_never_grades_is_refused() -> None:
    # An exact case naming a template would read as if typryx graded it.
    with pytest.raises(ValueError, match="typed_template"):
        EvalCase.from_dict(
            {"id": "c", "prompt": "p", "expected": "x", "typed_template": "eval.outcome_met"}
        )


# ------------------------------------------------------------------
# What typryx said about itself stays on the score
# ------------------------------------------------------------------


def test_a_typed_score_keeps_the_served_model_template_and_distribution(typryx_fake) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer())
    grader = TypedGrader(TypryxClient(typryx_fake.url, "k1"))
    case = EvalCase(
        id="q1", prompt="p", grader=GraderKind.TYPED, typed_template="eval.answer_quality"
    )
    result = grader.grade(case, "a")
    # 0*0 + 1*0 + 2*0.25 + 3*0.75 = 2.75, over 3 levels above zero.
    assert result.value == pytest.approx(2.75 / 3)
    assert result.served_backend == "jev"
    assert result.served_model == "jev-1.14.0"
    assert result.typed_template == "eval.answer_quality"
    assert result.typed_template_version == "c953e7fb"
    assert result.probabilities == {"0": 0.0, "1": 0.0, "2": 0.25, "3": 0.75}
    score = result.to_score("q1")
    assert score.served_model == "jev-1.14.0"
    assert score.probabilities == {"0": 0.0, "1": 0.0, "2": 0.25, "3": 0.75}


def test_a_typed_answer_that_does_not_say_what_served_it_records_no_model(typryx_fake) -> None:
    # Never filled in: an absent model is None, not the backend name or "unknown".
    answer = _noul_answer()
    del answer["model"]
    del answer["backend"]
    typryx_fake.script("/v1/ask", 200, answer)
    result = TypedGrader(TypryxClient(typryx_fake.url, "k1")).grade(
        EvalCase(id="o1", prompt="p", grader=GraderKind.TYPED), "a"
    )
    assert result.served_backend is None
    assert result.served_model is None


def test_a_deterministic_score_carries_no_served_model() -> None:
    result = build_graders()[GraderKind.EXACT].grade(
        EvalCase(id="e", prompt="p", expected="x"), "x"
    )
    assert result.served_model is None
    assert result.probabilities is None


def test_the_store_keeps_what_served_each_typed_score(typryx_fake, tmp_path) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer(answer_id="a1"))
    typryx_fake.script("/v1/ask", 200, _noul_answer(answer_id="a2"))
    evalset = EvalSet(
        id="mixed",
        cases=[
            EvalCase(
                id="q1", prompt="p", grader=GraderKind.TYPED, typed_template="eval.answer_quality"
            ),
            EvalCase(id="o1", prompt="p", grader=GraderKind.TYPED),
            EvalCase(id="e1", prompt="p", expected="stub"),
        ],
    )
    run = run_eval(
        evalset,
        StubLLMAdapter(completion="stub"),
        model="stub",
        typed_client=TypryxClient(typryx_fake.url, "k1"),
    )
    with Store.open(tmp_path / "s.db") as store:
        store.save_run(run)
        loaded = store.load_run(run.id)
    assert loaded is not None
    by_case = {s.case_id: s for s in loaded.scores}
    assert by_case["q1"].served_backend == "jev"
    assert by_case["q1"].served_model == "jev-1.14.0"
    assert by_case["q1"].typed_template == "eval.answer_quality"
    assert by_case["q1"].typed_template_version == "c953e7fb"
    assert by_case["q1"].probabilities == {"0": 0.0, "1": 0.0, "2": 0.25, "3": 0.75}
    assert by_case["o1"].typed_template == "eval.outcome_met"
    assert by_case["o1"].probabilities == pytest.approx({"true": 0.9, "false": 0.1})
    assert by_case["e1"].served_model is None
    assert by_case["e1"].probabilities is None


def test_a_store_written_before_these_columns_reads_back_with_none(tmp_path) -> None:
    # A store from v0.4.0: `scores` has no served columns. Opening it must add
    # them as NULL, never fill them, and the old scores read back unchanged.
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE eval_runs (id TEXT PRIMARY KEY, model TEXT NOT NULL, started_at TEXT NOT NULL,
            finished_at TEXT, agent_id TEXT, agent_version TEXT);
        CREATE TABLE scores (id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES eval_runs(id), case_id TEXT NOT NULL,
            value REAL NOT NULL, tokens INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0.0);
        INSERT INTO eval_runs VALUES ('r1', 'm', '2026-12-01T00:00:00+00:00', NULL, NULL, NULL);
        INSERT INTO scores (run_id, case_id, value) VALUES ('r1', 'c1', 0.5);
        """
    )
    conn.commit()
    conn.close()
    with Store.open(db) as store:
        run = store.load_run("r1")
    assert run is not None
    [score] = run.scores
    assert score.value == 0.5
    assert score.served_model is None
    assert score.served_backend is None
    assert score.typed_template is None
    assert score.probabilities is None


# ------------------------------------------------------------------
# A judged case: typed when asked, the declared line otherwise
# ------------------------------------------------------------------


def test_judge_via_typed_grades_a_judged_case_with_answer_quality(typryx_fake) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer())
    graders = build_graders(
        judge_adapter=StubLLMAdapter(judge_value=0.1),
        typed_client=TypryxClient(typryx_fake.url, "k1"),
        judge_via_typed=True,
    )
    judge = graders[GraderKind.LLM_JUDGE]
    assert isinstance(judge, TypedGrader)
    case = EvalCase(id="j1", prompt="p", rubric="is it complete?", grader=GraderKind.LLM_JUDGE)
    result = judge.grade(case, "a")
    assert result.value == pytest.approx(2.75 / 3)
    [ask] = typryx_fake.requests
    assert ask["body"]["template"] == "eval.answer_quality"
    # The template takes the task and the answer; the rubric does not leave verdryx.
    assert ask["body"]["state"] == {"task": "p", "final_answer": "a"}


def test_a_judged_case_may_name_outcome_met_instead(typryx_fake) -> None:
    typryx_fake.script("/v1/ask", 200, _noul_answer(p_true=0.6))
    graders = build_graders(typed_client=TypryxClient(typryx_fake.url, "k1"), judge_via_typed=True)
    case = EvalCase(
        id="j1",
        prompt="p",
        rubric="r",
        grader=GraderKind.LLM_JUDGE,
        typed_template="eval.outcome_met",
    )
    result = graders[GraderKind.LLM_JUDGE].grade(case, "a")
    assert result.value == pytest.approx(0.6)
    [ask] = typryx_fake.requests
    assert ask["body"]["template"] == "eval.outcome_met"


def test_without_judge_via_typed_a_judged_case_reads_the_declared_line(typryx_fake) -> None:
    graders = build_graders(
        judge_adapter=StubLLMAdapter(judge_value=0.4),
        typed_client=TypryxClient(typryx_fake.url, "k1"),
    )
    assert isinstance(graders[GraderKind.LLM_JUDGE], LLMJudgeGrader)
    assert typryx_fake.requests == []


def test_judge_via_typed_with_no_typryx_is_refused() -> None:
    with pytest.raises(ValueError, match="typryx"):
        build_graders(judge_adapter=StubLLMAdapter(judge_value=0.4), judge_via_typed=True)


def test_eval_judge_via_typed_without_typed_url_dies_naming_both_flags(tmp_path, capsys) -> None:
    evalset = EvalSet(
        id="j", cases=[EvalCase(id="j1", prompt="p", rubric="r", grader=GraderKind.LLM_JUDGE)]
    )
    path = tmp_path / "j.json"
    evalset.save(path)
    with pytest.raises(SystemExit):
        main(
            [
                "eval",
                str(path),
                "--model",
                "stub",
                "--db",
                str(tmp_path / "s.db"),
                "--judge-via-typed",
            ]
        )
    err = capsys.readouterr().err
    assert "--judge-via-typed" in err
    assert "--typed-url" in err


def test_run_eval_stamps_its_run_id_on_a_typed_judge_too(typryx_fake) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer())
    evalset = EvalSet(
        id="j", cases=[EvalCase(id="j1", prompt="p", rubric="r", grader=GraderKind.LLM_JUDGE)]
    )
    graders = build_graders(typed_client=TypryxClient(typryx_fake.url, "k1"), judge_via_typed=True)
    run = run_eval(evalset, StubLLMAdapter(completion="a"), model="stub", graders=graders)
    [ask] = typryx_fake.requests
    assert ask["body"]["run_id"] == run.id


# ------------------------------------------------------------------
# The printout names what served the verdicts
# ------------------------------------------------------------------


def _eval_mixed(typryx_fake, tmp_path: Path, *extra: str) -> str:
    evalset = EvalSet(
        id="j",
        cases=[
            EvalCase(id="j1", prompt="p", rubric="r", grader=GraderKind.LLM_JUDGE),
            EvalCase(id="o1", prompt="p", grader=GraderKind.TYPED),
        ],
    )
    path = tmp_path / "j.json"
    evalset.save(path)
    main(
        [
            "eval",
            str(path),
            "--model",
            "stub",
            "--db",
            str(tmp_path / "s.db"),
            "--typed-url",
            typryx_fake.url,
            "--typed-key-file",
            str(_key_file(tmp_path)),
            "--judge-via-typed",
            *extra,
        ]
    )
    return ""


def test_eval_prints_which_model_served_the_typed_verdicts(typryx_fake, tmp_path, capsys) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer())
    typryx_fake.script("/v1/ask", 200, _noul_answer())
    _eval_mixed(typryx_fake, tmp_path)
    out = capsys.readouterr().out
    assert "typed verdicts served by jev/jev-1.14.0: 2 of 2" in out
    assert "served model changed" not in out


def test_eval_says_so_when_the_served_model_changed_inside_one_run(
    typryx_fake, tmp_path, capsys
) -> None:
    typryx_fake.script("/v1/ask", 200, _score_answer(model="jev-1.13.0"))
    typryx_fake.script("/v1/ask", 200, _noul_answer(model="jev-1.14.0"))
    _eval_mixed(typryx_fake, tmp_path)
    out = capsys.readouterr().out
    assert "jev/jev-1.13.0: 1 of 2" in out
    assert "jev/jev-1.14.0: 1 of 2" in out
    assert "served model changed during this run" in out


def test_eval_names_a_typed_verdict_whose_model_typryx_did_not_report(
    typryx_fake, tmp_path, capsys
) -> None:
    answer = _noul_answer()
    del answer["model"]
    del answer["backend"]
    typryx_fake.script("/v1/ask", 200, _score_answer())
    typryx_fake.script("/v1/ask", 200, answer)
    _eval_mixed(typryx_fake, tmp_path)
    out = capsys.readouterr().out
    assert "not reported by typryx: 1 of 2" in out


def test_a_judged_case_graded_through_typryx_posts_no_label(typryx_fake) -> None:
    # A judged case's `expected` is a reference answer for the judge, not a
    # yes, a no or a level: it is never sent to typryx as a truth.
    typryx_fake.script("/v1/ask", 200, _score_answer())
    graders = build_graders(typed_client=TypryxClient(typryx_fake.url, "k1"), judge_via_typed=True)
    case = EvalCase(
        id="j1",
        prompt="capital of France?",
        expected="Paris",
        rubric="r",
        grader=GraderKind.LLM_JUDGE,
    )
    result = graders[GraderKind.LLM_JUDGE].grade(case, "Paris")
    assert result.value == pytest.approx(2.75 / 3)
    assert [r["path"] for r in typryx_fake.requests] == ["/v1/ask"]


@pytest.mark.parametrize(
    ("levels", "reason"),
    [
        ({"1": 1.0, "3": 0.0}, "typed_levels_not_contiguous"),
        ({"2": 0.5, "3": 0.5}, "typed_levels_not_contiguous"),
        ({"0": 0.0, "1": 0.0, "2": 0.0, "3": 1.5}, "typed_value_out_of_range"),
        ({"0": 0.5, "x": 0.5}, "typed_levels_not_contiguous"),
    ],
)
def test_a_score_answer_whose_levels_cannot_give_a_value_is_unanswered(
    typryx_fake, levels: dict[str, float], reason: str
) -> None:
    from verdryx.graders import TypedUnanswered

    typryx_fake.script("/v1/ask", 200, _score_answer(levels=levels))
    grader = TypedGrader(TypryxClient(typryx_fake.url, "k1"))
    case = EvalCase(
        id="q1", prompt="p", grader=GraderKind.TYPED, typed_template="eval.answer_quality"
    )
    with pytest.raises(TypedUnanswered) as info:
        grader.grade(case, "a")
    assert info.value.reason == reason


def test_a_typed_template_on_a_judged_case_without_judge_via_typed_is_said(
    tmp_path, capsys
) -> None:
    evalset = EvalSet(
        id="j",
        cases=[
            EvalCase(
                id="j1",
                prompt="p",
                rubric="r",
                grader=GraderKind.LLM_JUDGE,
                typed_template="eval.answer_quality",
            )
        ],
    )
    path = tmp_path / "j.json"
    evalset.save(path)
    main(["eval", str(path), "--model", "stub", "--db", str(tmp_path / "s.db")])
    err = capsys.readouterr().err
    assert "1 judged case(s) name a typed_template" in err
    assert "--judge-via-typed" in err
