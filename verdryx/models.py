"""Core data types for Verdryx.

Verdryx is the quality-evaluation and drift plane of the TAIPANBOX
agent-governance stack: it measures whether an operator's own agents did
their job correctly. Every dataclass here describes a piece of that
measurement -- a test case, a grading result, a run, a baseline to compare
against, and the drift report that comes out of the comparison. Nothing in
this module performs I/O; loading/saving lives in :mod:`verdryx.store` and
grading behavior lives in :mod:`verdryx.graders`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

# ------------------------------------------------------------------
# Outcome-tag vocabulary shared by graders.py (OutcomeTagGrader) and
# costper.py (named accessors on CostPerOutcomeReport). Defined once here so
# both modules agree on the same three strings without importing each other.
# ------------------------------------------------------------------

OUTCOME_RESOLVED = "case_resolved"
OUTCOME_ESCALATED = "escalated"
OUTCOME_ABANDONED = "abandoned"

#: Default OutcomeTagGrader mapping. Callers may pass their own mapping to
#: OutcomeTagGrader; this is only the out-of-the-box default.
DEFAULT_OUTCOME_SCORES: dict[str, float] = {
    OUTCOME_RESOLVED: 1.0,
    OUTCOME_ESCALATED: 0.5,
    OUTCOME_ABANDONED: 0.0,
}


class GraderKind(StrEnum):
    """The variants of Grader an EvalCase can select (see graders.py for the
    behavior each kind maps to). A plain string Enum so it round-trips
    through JSON (eval set files) and SQLite (stored runs) without a lookup
    table.
    """

    EXACT = "exact"
    REGEX = "regex"
    OUTCOME_TAG = "outcome_tag"
    LLM_JUDGE = "llm_judge"
    TOOL_TRACE = "tool_trace"
    #: Asks typryx (an optional, separate service) a typed question about
    #: the case's output instead of a priced judge writing a number in
    #: prose. Only registered when the caller supplies a typryx address
    #: (see graders.build_graders and cli.py's --typed-url); see
    #: graders.TypedGrader.
    TYPED = "typed"


#: The grader kinds typryx can grade: a typed case always, and a judged case
#: when the caller grades judged cases through typryx (``--judge-via-typed``).
#: Only these may name a ``typed_template``.
TYPRYX_GRADABLE: tuple[GraderKind, ...] = (GraderKind.TYPED, GraderKind.LLM_JUDGE)


@dataclass
class EvalCase:
    """One test case in an EvalSet.

    Args:
        id: Stable identifier, unique within its EvalSet. Deliberately not
            auto-generated (e.g. via uuid4): case ids must stay the same
            across repeated runs of the same eval set so Scores can be
            compared case-by-case over time.
        prompt: The input sent to the model under evaluation. For
            GraderKind.OUTCOME_TAG cases, this field instead holds the raw
            outcome tag to grade (e.g. "case_resolved") -- there is nothing
            to prompt a model with when grading an already-recorded
            production outcome; see verdryx.cli's eval loop.
        expected: Ground truth for ExactGrader/RegexGrader. For RegexGrader
            this is a pattern, not a literal string. For GraderKind.TYPED,
            this is instead the human label for the case, if the caller has
            one: not validated here, since typryx's answer type (noul,
            score, or choice) is only known once the case is actually asked
            (see graders.TypedGrader.grade). Optional even for a typed case:
            a case with no expected value is graded but never posts an
            outcome back to typryx.
        rubric: Grading instructions for LLMJudgeGrader.
        grader: Which GraderKind grades this case. Defaults to EXACT.
        tools: Provider-shape tool definitions passed to the adapter
            verbatim, for GraderKind.TOOL_TRACE cases (see
            LLMAdapter.complete_with_tools in graders.py). Required
            (non-empty) for tool_trace cases; an error on any other grader.
        expected_tools: Ordered expected tool NAMES for GraderKind.TOOL_TRACE
            cases (see ToolTraceGrader in graders.py). An empty list is
            legal and means the model is expected to call no tools at all.
            Required for tool_trace cases; an error on any other grader.
        typed_template: Which typryx template asks about this case, e.g.
            ``eval.answer_quality`` or ``eval.outcome_met``. Only valid on a
            case typryx can grade: a ``typed`` case, or an ``llm_judge`` case
            when the caller grades judged cases through typryx
            (``--judge-via-typed``). None means the grader's own default:
            the client's template for a typed case (``--typed-template``,
            itself defaulting to ``eval.outcome_met``), and
            ``eval.answer_quality`` for a judged one. Never a template the
            case did not name: a typo here is refused by typryx as
            ``unknown_template``, a refusal that fails the run.
    """

    id: str
    prompt: str
    expected: str | None = None
    rubric: str | None = None
    grader: GraderKind = GraderKind.EXACT
    tools: list[dict[str, object]] | None = None
    expected_tools: list[str] | None = None
    typed_template: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        for field_name in ("id", "prompt"):
            if field_name not in data:
                raise ValueError(f"missing the required field {field_name!r}")
        raw_grader = data.get("grader", GraderKind.EXACT.value)
        try:
            grader = GraderKind(raw_grader)
        except ValueError:
            allowed = ", ".join(g.value for g in GraderKind)
            raise ValueError(f"field 'grader': {raw_grader!r} is not one of {allowed}") from None

        tools = data.get("tools")
        expected_tools = data.get("expected_tools")
        if grader == GraderKind.TOOL_TRACE:
            if "tools" not in data:
                raise ValueError("grader 'tool_trace' requires the field 'tools'")
            if not isinstance(tools, list):
                raise ValueError("field 'tools' must be a list")
            if not tools:
                raise ValueError("field 'tools' must not be empty for grader 'tool_trace'")
            for i, tool in enumerate(tools):
                if not isinstance(tool, dict):
                    raise ValueError(f"field 'tools'[{i}] must be an object")
            if "expected_tools" not in data:
                raise ValueError("grader 'tool_trace' requires the field 'expected_tools'")
            if not isinstance(expected_tools, list):
                raise ValueError("field 'expected_tools' must be a list")
            for i, name in enumerate(expected_tools):
                if not isinstance(name, str) or not name:
                    raise ValueError(f"field 'expected_tools'[{i}] must be a non-empty string")
        else:
            if tools is not None:
                raise ValueError("field 'tools' is only valid with grader tool_trace")
            if expected_tools is not None:
                raise ValueError("field 'expected_tools' is only valid with grader tool_trace")

        typed_template = data.get("typed_template")
        if typed_template is not None:
            if grader not in TYPRYX_GRADABLE:
                allowed = " or ".join(g.value for g in TYPRYX_GRADABLE)
                raise ValueError(f"field 'typed_template' is only valid with grader {allowed}")
            if not isinstance(typed_template, str) or not typed_template.strip():
                raise ValueError("field 'typed_template' must be a non-empty template id")

        return cls(
            id=data["id"],
            prompt=data["prompt"],
            expected=data.get("expected"),
            rubric=data.get("rubric"),
            grader=grader,
            tools=tools,
            expected_tools=expected_tools,
            typed_template=typed_template,
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "prompt": self.prompt, "grader": self.grader.value}
        if self.expected is not None:
            d["expected"] = self.expected
        if self.rubric is not None:
            d["rubric"] = self.rubric
        if self.tools is not None:
            d["tools"] = self.tools
        if self.expected_tools is not None:
            d["expected_tools"] = self.expected_tools
        if self.typed_template is not None:
            d["typed_template"] = self.typed_template
        return d


@dataclass
class EvalSet:
    """A named collection of EvalCase records loaded from / saved to JSON."""

    id: str
    cases: list[EvalCase] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalSet:
        if "id" not in data:
            raise ValueError("the eval set is missing the required field 'id'")
        cases_raw = data.get("cases", [])
        if not isinstance(cases_raw, list):
            raise ValueError("field 'cases' must be a list")
        cases = []
        for i, c in enumerate(cases_raw):
            if not isinstance(c, dict):
                raise ValueError(f"case #{i + 1} must be an object")
            try:
                cases.append(EvalCase.from_dict(c))
            except ValueError as e:
                hint = f" ({c.get('id')!r})" if c.get("id") else ""
                raise ValueError(f"case #{i + 1}{hint}: {e}") from e
        return cls(id=data["id"], cases=cases)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "cases": [c.to_dict() for c in self.cases]}

    @classmethod
    def load(cls, path: str | Path) -> EvalSet:
        """Load an eval set from a JSON file. See README.md for the shape.

        Raises ValueError with the file named and the offending case and field
        pointed at, rather than letting a raw KeyError/JSONDecodeError
        traceback reach an operator who ran this by hand.
        """
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as e:
            raise ValueError(f"{path}: cannot read: {e}") from e
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON: {e}") from e
        if not isinstance(data, dict):
            raise ValueError(f"{path}: top level must be a JSON object")
        try:
            return cls.from_dict(data)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Completion:
    """The parsed result of one model response, including the ordered
    tool_use names.

    Produced by LLMAdapter.complete_with_tools() (see graders.py) for a
    GraderKind.TOOL_TRACE case's single-turn model call: `text` is every
    text content block concatenated in order (may be empty when the
    response is tool_use blocks only), `tool_names` is the ordered list of
    tool_use block names the model chose (empty if it called no tools), and
    `tokens`/`cost_usd` mirror LLMAdapter.complete()'s own accounting so
    verdryx.cli's eval loop can fold them into Score exactly the way it
    already does for complete().
    """

    text: str
    tool_names: list[str]
    tokens: int
    cost_usd: float


@dataclass
class GradeResult:
    """What a Grader returns from grade(): a Score without a case_id.

    A grader only sees the EvalCase and the output being graded, not which
    stored run it belongs to, so it cannot build a full Score itself. The
    eval runner (verdryx.cli) attaches case_id via to_score() once grading
    completes.
    """

    value: float
    tokens: int = 0
    cost_usd: float = 0.0
    #: What typryx said about the verdict it gave; see `Score` for each field.
    #: All None for a grader that asks no typryx.
    served_backend: str | None = None
    served_model: str | None = None
    typed_template: str | None = None
    typed_template_version: str | None = None
    probabilities: dict[str, float] | None = None

    def to_score(self, case_id: str) -> Score:
        return Score(
            case_id=case_id,
            value=self.value,
            tokens=self.tokens,
            cost_usd=self.cost_usd,
            served_backend=self.served_backend,
            served_model=self.served_model,
            typed_template=self.typed_template,
            typed_template_version=self.typed_template_version,
            probabilities=self.probabilities,
        )


@dataclass
class Score:
    """One case's grade within an EvalRun.

    cost_usd is threaded through end to end (here, the SQLite store, and
    EvalRun's rollup properties). For GraderKind.LLM_JUDGE cases it is
    populated from verdryx.pricing.PriceBook against the judge call's token
    usage (see graders.py's LLMJudgeGrader and AnthropicAdapter). The other
    three graders -- ExactGrader, RegexGrader, OutcomeTagGrader -- make no
    model call, so their Scores keep cost_usd at 0.0: there is genuinely
    nothing to price. Callers who already know the price from elsewhere
    (e.g. a tokenfuse export) can still populate cost_usd directly when
    constructing Score records themselves.
    """

    case_id: str
    value: float
    tokens: int = 0
    cost_usd: float = 0.0
    #: Set only on a score read back from the store after a person graded this
    #: case: who graded it, and what the model had said. `value` is then the
    #: person's and `model_value` is kept beside it, so nothing the model said
    #: is lost and nobody has to guess which of the two a mean rests on. Both
    #: stay None for every score a grader has just produced.
    graded_by: str | None = None
    model_value: float | None = None
    #: Set only on a score typryx gave (graders.TypedGrader), from typryx's own
    #: answer record: the backend and the model that served the verdict, the
    #: template and its version that asked, and the probability over the
    #: template's labels the value was computed from. They are what lets a
    #: later run say the model behind its verdicts changed, and what lets a
    #: reader see a 0.6 that was "0.6 sure of yes" apart from one that was
    #: "level 2 of 3". Each is None when typryx did not report it, never a
    #: guess: verdryx does not choose typryx's backend and does not name it.
    served_backend: str | None = None
    served_model: str | None = None
    typed_template: str | None = None
    typed_template_version: str | None = None
    probabilities: dict[str, float] | None = None


@dataclass
class Unanswered:
    """One eval case a grader could not answer: typryx answered it
    unanswered, or the LLM judge's reply was refused.

    `graders.TypedGrader.grade` raises `graders.TypedUnanswered` (carrying
    exactly these three fields) when typryx's response has `unanswered:
    true`, and `graders.LLMJudgeGrader.grade` raises
    `graders.JudgeUnanswered` when the judge's reply is not the declared
    score line alone (its `answer_id` is empty, and `reason` is the
    parser's word, e.g. "judge_no_score_line"). Both are
    `graders.GradeUnanswered`; `cli.run_eval` catches that per case and appends one of these to
    `EvalRun.unanswered` instead of letting it end the whole run. It never
    becomes a `Score`: verdryx invariant 8 (CLAUDE.md) says an unmeasured
    indicator is never a zero, and a fabricated `Score(value=0.0)` here
    would be indistinguishable from a real, confident "no".

    `answer_id`/`reason` are typryx's own, unmodified, so an operator can
    trace one back to typryx's own record; `reason` is what the printout
    groups by (e.g. "label_mass_too_low").

    `@decided 2026-09-25` (paraphrase): an unanswered typed case is counted
    apart with its reason, gets no score and is never a zero, and the run
    is saved with that count shown beside the mean -- see
    features/typed-grader.feature. Before this, a single unanswered case
    failed the whole run (verdryx#42's own gap): a 60-case run against a
    real backend could never complete (3 of 60 asks come back unanswered
    every time, measured through a local Ollama backend on 2026-09-25), and
    any outcomes already posted for earlier cases stayed in typryx's ledger
    while the run itself was thrown away.
    """

    case_id: str
    answer_id: str
    reason: str


@dataclass
class EvalRun:
    """One execution of an EvalSet against one model.

    Args:
        agent_id: Whose run this was, as an Agent Passport id
            (``agent://<trust-domain>/<name>``), or None when nobody said.

            The subject of a run is the AGENT and not the case, and that is
            a claim about this type rather than a convenience. A run holds
            one `model`, `cli.run_eval` drives every case through one
            adapter, and `cli._cmd_eval` already stamps one `--agent-id`
            onto every event the run emits and onto its OTLP span. There has
            never been a place in this shape to say "case c1 was agent A and
            case c2 was agent B", so a per-score subject would be a column
            nothing in this repository could fill.

            It was known at the moment the run was written and was thrown
            away, which is the whole reason `slo.SLI_QUALITY_FLOOR` reported
            itself unmeasured until 2026-08-26: a score could not be joined
            to a fleet subject, so an entire indicator was dark for a
            missing column rather than for missing data.

            None and `""` both mean "no subject" and `store` keeps one
            spelling of it. Never a fabricated one: not the model, not a
            placeholder, not the first subject the store happens to hold.
            An unattributed score is counted by `slo.compute_slo` and put in
            nobody's numbers, because a fleet must not score better for
            being less identified.
    """

    id: str
    model: str
    started_at: datetime
    finished_at: datetime | None = None
    scores: list[Score] = field(default_factory=list)
    agent_id: str | None = None
    #: Which build of the agent this run was made against: a git sha, a prompt
    #: version, any label the operator gives `verdryx eval --agent-version`.
    #: None when nobody said, and never inferred. It is what lets a finding name
    #: the version that changed (`findings.find_suspect`) and lets a registered
    #: fix be tested only by runs of the build that carries it.
    agent_version: str | None = None
    #: Cases a grader could not answer (typryx unanswered, a refused judge
    #: reply), counted apart from `scores`
    #: rather than scored 0.0 or failing the run -- see `Unanswered`.
    #: Default empty: every non-typed run, and every typed run that ran
    #: before this field existed (an older store's row hydrates this as
    #: `[]`, never a guess -- see store.py's SCHEMA_VERSION comment).
    unanswered: list[Unanswered] = field(default_factory=list)

    @property
    def mean_score(self) -> float:
        """Mean of all SCORED case scores, or 0.0 if none were scored yet.

        Unaffected by `unanswered`: an Unanswered entry never becomes a
        Score, so it was never in this sum to begin with, and a run where
        every case came back unanswered still returns 0.0 here -- the same
        float a run with no cases at all would return. The two are NOT the
        same fact, and this property alone cannot tell them apart; that is
        exactly why `cases_asked` exists and why `cli._cmd_eval`'s printout
        checks `scores` before trusting this number (see the "unmeasured"
        line there rather than printing 0.000).
        """
        if not self.scores:
            return 0.0
        return sum(s.value for s in self.scores) / len(self.scores)

    @property
    def cases_asked(self) -> int:
        """Scored + unanswered: how many cases actually got asked at all.

        `len(scores)` alone undercounts whenever some cases came back
        unanswered -- this is the denominator the printout's "N of M asked"
        and "0 of M answered" lines use (verdryx.cli._cmd_eval), and the
        one a reader needs beside `mean_score` to tell "every case failed"
        from "nothing could be asked".
        """
        return len(self.scores) + len(self.unanswered)

    @property
    def human_graded(self) -> int:
        """How many of the scored cases carry a person's grade."""
        return sum(1 for s in self.scores if s.graded_by is not None)

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens for s in self.scores)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.scores)


@dataclass
class Baseline:
    """A frozen reference mean_score that DriftReport compares against.

    Baseline snapshots EvalRun.mean_score at the moment it is set rather
    than pointing live at the run, so a baseline's value cannot silently
    shift if the underlying run were ever re-saved.
    """

    id: str
    eval_run_id: str
    mean_score: float
    created_at: datetime
    label: str = ""


@dataclass
class DriftReport:
    """Result of comparing recent eval runs against a stored Baseline.

    Args:
        baseline_id: Which Baseline this report was computed against.
        window: Number of most-recent eval runs pooled into mean_score.
        mean_score: Mean of all case scores across the windowed runs.
        delta: mean_score - baseline.mean_score. Negative means the
            windowed runs scored lower than the baseline.
        verdict: "regressed" if delta dropped at or past the configured
            threshold, OR if the significance check below flags it,
            "on-track" otherwise. See verdryx.drift.
        baseline_n: Number of individual case scores the significance check
            was run against, reloaded from the baseline's original eval run.
            0 when that run's scores were not supplied to compute_drift (the
            comparison then falls back to the flat threshold alone).
        t_statistic: Welch's t-statistic for recent scores vs. the
            baseline run's scores, or None when baseline_n is 0 or either
            sample has fewer than 2 values (variance undefined).
            Informational: the verdict itself is driven by ci_low/ci_high,
            not this value.
        ci_low: Lower bound of the bootstrap confidence interval on delta
            (recent mean - baseline mean), or None when baseline_n is 0.
        ci_high: Upper bound of that interval, or None. When ci_high < 0,
            the drop is significant at the configured confidence level even
            if it is smaller than `threshold`, and the verdict reflects
            that.
    """

    baseline_id: str
    window: int
    mean_score: float
    delta: float
    verdict: Literal["on-track", "regressed"]
    baseline_n: int = 0
    t_statistic: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass
class OutcomeCost:
    """Cost statistics for one outcome tag (or the "overall" pseudo-tag)."""

    outcome: str
    count: int
    total_cost_usd: float
    mean_cost_usd: float


@dataclass
class CostPerOutcomeReport:
    """Result of verdryx.costper.cost_per_outcome().

    by_outcome covers whatever outcome tags actually appear in the input
    records (operators may configure OutcomeTagGrader with a custom
    vocabulary beyond the three defaults), so it is a plain dict rather than
    three fixed fields. The resolved/escalated/abandoned properties are
    named convenience accessors for the three tags Verdryx ships as
    defaults; they return None if that tag never appeared in the input.
    """

    by_outcome: dict[str, OutcomeCost]
    overall: OutcomeCost

    def get(self, outcome: str) -> OutcomeCost | None:
        return self.by_outcome.get(outcome)

    @property
    def resolved(self) -> OutcomeCost | None:
        return self.by_outcome.get(OUTCOME_RESOLVED)

    @property
    def escalated(self) -> OutcomeCost | None:
        return self.by_outcome.get(OUTCOME_ESCALATED)

    @property
    def abandoned(self) -> OutcomeCost | None:
        return self.by_outcome.get(OUTCOME_ABANDONED)


@dataclass
class SloMeasurement:
    """One SLI measured over one subject in one window.

    A ratio of good events over eligible events, never a mean of scores. The
    distinction is the whole reason this type exists rather than reusing
    `DriftReport`: a mean cannot be turned into a budget, and it hides the
    distribution the budget is pricing. Two fleets with the same mean score,
    one steady and one alternating between perfect and useless, have very
    different reliability and identical means.

    `remaining` is a FRACTION of the error budget and goes negative when the
    budget is overspent. That is not a defect to clamp: minus one means the
    subject has spent twice the failures the objective allows, and an operator
    reading "0%" for both that and a budget exactly used up would be told two
    very different situations look the same.

    `ci_low`/`ci_high` are the Wilson interval, and they are here because the
    ratio alone is not evidence. Three runs out of four is 0.75 and says
    almost nothing; three hundred out of four hundred is the same ratio and
    says a great deal. Anything acting on `observed` without reading `events`
    is acting on noise.
    """

    sli: str
    subject: str
    observed: float
    target: float
    events: int
    good: int
    ci_low: float
    ci_high: float
    remaining: float
    burn_rate: float
    #: How many runs the burn RATE was computed over, which is a different and
    #: much smaller number than `events`. Zero means the rate could not be
    #: measured at all (no usable timestamp, or too few recent runs) and must
    #: not be read as "burning at zero": the two look identical in the float
    #: and are opposite facts.
    burn_events_seen: int
    trigger: str | None
    measured: bool = True
    unmeasured_reason: str = ""


@dataclass
class SloReport:
    """Every SLI measured over every subject, plus what could not be measured.

    `unattributed` is not a footnote. A run whose identity field is empty
    cannot be grouped, so it appears in no subject's numbers, and a report
    that quietly dropped those runs would show a fleet that looks better the
    less of it is identified. The count is carried here so the figure a reader
    acts on always arrives beside how much of the estate it covers.

    `blind_spots` carries the windows that hold too few runs to fire at the
    observed event rate. A burn-rate alert that can never trigger reports
    exactly like one that has nothing to report, which is the failure this
    estate names most often in its own tooling.

    `unattributed_scores` is the same rule applied to the OTHER input. Scores
    arrive from the eval store keyed by `agent_id`, and one written by a
    `verdryx eval` that was never given `--agent-id` belongs to nobody. It is
    counted here for exactly the reason above, and it is worth saying that the
    two counters can disagree: a fleet can be well identified on the gateway
    and badly identified in its eval store, or the reverse, and one number
    covering both would hide which.
    """

    window: str
    identity_field: str
    subjects: dict[str, list[SloMeasurement]]
    unattributed_runs: int
    total_runs: int
    blind_spots: list[str]
    cost_reference_usd: float | None
    #: How many supplied scores carried no subject, and how many arrived at
    #: all. Zero and zero when no scores were supplied, which is a different
    #: fact from scores supplied and all of them unattributed: the second
    #: shows a non-zero `total_scores`.
    unattributed_scores: int = 0
    total_scores: int = 0
    #: For each (subject, sli) that fired `exhausted` or `fast_burn`: the
    #: identifiers of the judged units that failed that indicator, newest
    #: first and capped (`slo.EVIDENCE_CAP`). `trace:<run_id>` for a gateway
    #: run, `eval:<eval_run_id>:<case_id>` for a stored score. Empty for every
    #: other (subject, sli); a finding reads it, nothing else does.
    evidence: dict[tuple[str, str], list[str]] = field(default_factory=dict)


# ------------------------------------------------------------------
# Findings and the fixes registered against them
# ------------------------------------------------------------------

#: What kind of failure a finding records. `drift` is a regression against a
#: stored baseline; the two `slo_*` kinds are the two triggers that reach the
#: bus (`slo.TRIGGER_EXHAUSTED`, `slo.TRIGGER_FAST_BURN`). A slow burn is
#: reported and never recorded, for the reason it is never put on the bus.
FINDING_DRIFT = "drift"
FINDING_SLO_EXHAUSTED = "slo_exhausted"
FINDING_SLO_FAST_BURN = "slo_fast_burn"
FINDING_KINDS = (FINDING_DRIFT, FINDING_SLO_EXHAUSTED, FINDING_SLO_FAST_BURN)

#: `open`: seen and not being fixed. `fix_pending`: a fix is registered and
#: no run since has decided it. `closed`: a fix was verified.
STATUS_OPEN = "open"
STATUS_FIX_PENDING = "fix_pending"
STATUS_CLOSED = "closed"
FINDING_STATUSES = (STATUS_OPEN, STATUS_FIX_PENDING, STATUS_CLOSED)

FIX_PENDING = "pending"
FIX_VERIFIED = "verified"
FIX_FAILED = "failed"


@dataclass
class Fix:
    """One attempt to fix a finding, and what the next runs said about it.

    `result` is the last evaluation: for `verified` and `failed` the numbers
    that decided it and the runs they were taken over, for `pending` the
    reason it is still undecided (no run since, too few runs to measure).
    A `pending` fix is never `verified` for want of data: an unmeasured
    indicator is not a pass (CLAUDE.md invariant 8).
    """

    id: str
    finding_id: str
    note: str
    registered_at: datetime
    #: The agent build the fix ships in. When set, only runs that carry this
    #: version can test it (see `findings.runs_that_test_a_fix`).
    version: str | None = None
    status: str = FIX_PENDING
    evaluated_at: datetime | None = None
    result: dict[str, Any] = field(default_factory=dict)


@dataclass
class Finding:
    """A recorded quality failure: who, over what, what kind, shown by which runs.

    Everything here is computed from the stores and traces on disk, so a
    finding is as useful with no model reachable as with one.

    `agent_id` is None for a regression nobody attributed; it is kept and says
    so rather than being dropped, because a finding that only exists for
    labelled agents hides exactly the runs nobody labelled.

    `suspect_*` is the model or version that changed across the runs examined,
    and `suspect_note` always says which of three things it is: a change, no
    change, or nothing to compare. `suspect_model`/`suspect_version` are None
    in the last two, and the note is what tells them apart.

    `fixes` is the history of attempts, oldest first; a failed one stays on the
    record when the finding is reopened.
    """

    id: str
    dedupe_key: str
    agent_id: str | None
    kind: str
    sli: str | None
    window: str
    status: str
    opened_at: datetime
    last_seen_at: datetime
    seen_count: int
    evidence: list[str]
    detail: dict[str, Any]
    suspect_model: str | None
    suspect_version: str | None
    suspect_since_run: str | None
    suspect_note: str
    closed_at: datetime | None = None
    fixes: list[Fix] = field(default_factory=list)


# ------------------------------------------------------------------
# People who may write into the store
# ------------------------------------------------------------------

#: A `reviewer` can write a human grade. An `uploader` is a principal that only
#: puts results in and holds a key to say so: it can never grade, whatever it
#: presents. A name that is not registered at all can do neither.
ROLE_REVIEWER = "reviewer"
ROLE_UPLOADER = "uploader"
ROLES = (ROLE_REVIEWER, ROLE_UPLOADER)


@dataclass(frozen=True)
class Principal:
    """A registered name with a role. The key itself is never held, only its hash."""

    name: str
    role: str
    created_at: datetime


@dataclass(frozen=True)
class HumanGrade:
    """One person's grade of one case, kept with who gave it and when.

    A case can carry several, oldest first; the newest is the one the run's
    mean, drift and the error budget read, and the older ones stay on record.
    """

    run_id: str
    case_id: str
    value: float
    author: str
    created_at: datetime
    note: str = ""
