"""Which model served each agent, and whether its graded set is due again.

A router, a model table or a provider can move an agent's traffic to another
model without anyone touching the agent. The eval run that proved the old model
good enough then measures something no longer running. tokenfuse writes into
its trace the model each call was actually sent to, after its router rewrote
the request (`costper.read_served_models`); this module reads those calls and
answers two questions:

- `detect_swaps`: for each agent (or key), which models served it, from when
  to when, and which of them appeared or stopped inside the window read;
- `rerun_checks`: against the eval store, whether a model began serving the
  agent after its last eval run, or the model that run evaluated stopped
  serving it. Either makes the graded set due again.

It reports and does not rerun. A rerun calls the model under evaluation, which
is priced, and nothing priced runs by default (CLAUDE.md invariant 5): the CLI
prints the `verdryx eval` command to run, and `verdryx drift` compares the new
run with the old one.

The subject is the agent or the key, never a route: tokenfuse's trace has no
route column, and inventing one here would be invariant 4's failure. A call
nobody can attribute is counted and kept out of every subject (invariant 8),
and a call the gateway refused served no model and is counted apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, NamedTuple

from verdryx.costper import is_refused_decision
from verdryx.models import EvalRun

#: The trace columns a subject may be taken from.
SUBJECT_FIELDS = ("agent_id", "key_id")

#: Fewer served calls than this and a subject's model change cannot be told
#: from a mix: with a third of six calls at each end, two calls of each model
#: are the least that can say one stopped and another began.
MIN_CALLS = 6


class ServedCall(NamedTuple):
    """One traced call: when, which model it was sent to, whose, and what the
    gateway decided. `ts_millis` is None when the trace row had no time."""

    ts_millis: int | None
    model: str
    agent_id: str
    key_id: str
    decision: str


@dataclass(frozen=True)
class ServedModel:
    """One model that served a subject: its first and last call in the window
    read (milliseconds since the epoch) and how many calls it served."""

    model: str
    first_seen_ms: int
    last_seen_ms: int
    calls: int


@dataclass
class SubjectModels:
    """The models that served one subject, ordered by when each first served.

    `first_ms` and `last_ms` bound the subject's own served calls. A change is
    read from the subject's calls in time order, its first third against its
    last third: a model is *new* when it served none of the first third and
    some of the last, and *gone* when it served some of the first third and
    none of the last. A router that mixes models (A, B, A, B) shows both at
    both ends and is no change; a model taking over shows only at one end.
    Both are changes inside the window read: a window that starts after a
    change cannot see it.

    Under MIN_CALLS served calls the subject is `measured=False`: a change and
    a mix look the same in so few calls, and the report says so rather than
    calling it either.
    """

    subject: str
    models: list[ServedModel]
    first_ms: int
    last_ms: int
    calls: int = 0
    head_models: frozenset[str] = frozenset()
    tail_models: frozenset[str] = frozenset()

    @property
    def measured(self) -> bool:
        return self.calls >= MIN_CALLS

    @property
    def new_models(self) -> list[ServedModel]:
        if not self.measured:
            return []
        return [
            m
            for m in self.models
            if m.model not in self.head_models and m.model in self.tail_models
        ]

    @property
    def gone_models(self) -> list[ServedModel]:
        if not self.measured:
            return []
        return [
            m
            for m in self.models
            if m.model in self.head_models and m.model not in self.tail_models
        ]

    @property
    def swapped(self) -> bool:
        return bool(self.new_models or self.gone_models)


@dataclass
class SwapReport:
    """What `detect_swaps` read, and what it set aside and why."""

    by: str
    subjects: list[SubjectModels] = field(default_factory=list)
    calls_read: int = 0
    #: Refused by the breaker or by the policy plane: no model served them.
    refused_calls: int = 0
    #: No subject in the chosen field: counted, never put in a subject.
    unattributed_calls: int = 0
    #: No time on the row: it cannot say when a model served.
    untimed_calls: int = 0
    #: No model on the row: it cannot say which model served, and an empty
    #: name is never counted as a model.
    unnamed_calls: int = 0


@dataclass
class RerunCheck:
    """Whether one agent's graded set is due again, and the reasons."""

    subject: str
    due: bool
    reasons: list[str]
    last_run_id: str | None = None
    last_run_model: str | None = None
    last_run_started: datetime | None = None
    #: Models that began serving the agent after its last eval run.
    new_models: list[str] = field(default_factory=list)


def iso_ms(ms: int) -> str:
    """An epoch-milliseconds instant as UTC ISO 8601 to the second, with Z."""
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_swaps(calls: list[ServedCall], *, by: str = "agent_id") -> SwapReport:
    """Group served calls by subject and say which models served each, when.

    Args:
        calls: from `costper.read_served_models`, in any order.
        by: "agent_id" or "key_id", the trace column a subject is taken from.

    Raises:
        ValueError: when `by` is not one of `SUBJECT_FIELDS`.
    """
    if by not in SUBJECT_FIELDS:
        raise ValueError(f"subjects are taken from agent_id or key_id, not {by!r}")
    report = SwapReport(by=by, calls_read=len(calls))
    per_subject: dict[str, dict[str, list[int]]] = {}
    for call in calls:
        if is_refused_decision(call.decision):
            report.refused_calls += 1
            continue
        subject = call.agent_id if by == "agent_id" else call.key_id
        if not subject:
            report.unattributed_calls += 1
            continue
        if call.ts_millis is None:
            report.untimed_calls += 1
            continue
        if not call.model:
            report.unnamed_calls += 1
            continue
        per_subject.setdefault(subject, []).append((call.ts_millis, call.model))

    for subject in sorted(per_subject):
        ordered = sorted(per_subject[subject])
        times: dict[str, list[int]] = {}
        for ts, model in ordered:
            times.setdefault(model, []).append(ts)
        served = [
            ServedModel(model=m, first_seen_ms=min(ts), last_seen_ms=max(ts), calls=len(ts))
            for m, ts in times.items()
        ]
        served.sort(key=lambda m: (m.first_seen_ms, m.model))
        third = len(ordered) // 3
        report.subjects.append(
            SubjectModels(
                subject=subject,
                models=served,
                first_ms=ordered[0][0],
                last_ms=ordered[-1][0],
                calls=len(ordered),
                head_models=frozenset(m for _, m in ordered[:third]),
                tail_models=frozenset(m for _, m in ordered[len(ordered) - third :])
                if third
                else frozenset(),
            )
        )
    return report


def rerun_checks(report: SwapReport, runs: list[EvalRun]) -> list[RerunCheck]:
    """For each agent in `report`, whether its graded set is due again.

    The agent's last eval run is its most recently started run in `runs`
    (`EvalRun.agent_id` equal to the subject). Due when either:

    - a model new in the window (`SubjectModels.new_models`), other than the
      one that run evaluated, first served the agent after that run started:
      the run never saw it;
    - the model that run evaluated is gone from the window
      (`SubjectModels.gone_models`): the run measured a model no longer
      serving it.

    An agent with no eval run is named as such and is neither due nor fine:
    there is no graded set to repeat. An agent with too few calls to tell a
    change from a mix is said to be that, and is not due. A run's model that never appears in the
    trace at all is not a reason on its own, since `verdryx eval --model` and
    the gateway may name one model differently.

    Raises:
        ValueError: when the report's subjects are keys, which eval runs do
            not carry.
    """
    if report.by != "agent_id":
        raise ValueError(
            "eval runs are attributed by agent_id; group the trace by agent_id to compare"
        )
    checks: list[RerunCheck] = []
    for subject in report.subjects:
        own = [r for r in runs if r.agent_id == subject.subject]
        if not own:
            checks.append(
                RerunCheck(
                    subject=subject.subject,
                    due=False,
                    reasons=["no eval run of this agent in the store"],
                )
            )
            continue
        last = max(own, key=lambda r: r.started_at)
        if not subject.measured:
            checks.append(
                RerunCheck(
                    subject=subject.subject,
                    due=False,
                    reasons=[
                        f"too few served calls to tell a change from a mix "
                        f"({subject.calls}, fewer than {MIN_CALLS})"
                    ],
                    last_run_id=last.id,
                    last_run_model=last.model,
                    last_run_started=last.started_at,
                )
            )
            continue
        started_ms = int(last.started_at.timestamp() * 1000)
        reasons: list[str] = []
        newer = [
            m for m in subject.new_models if m.first_seen_ms > started_ms and m.model != last.model
        ]
        for m in newer:
            reasons.append(
                f"{m.model} began serving this agent at {iso_ms(m.first_seen_ms)}, after "
                f"the last eval {last.id} at {iso_ms(started_ms)}"
            )
        for m in subject.gone_models:
            if m.model == last.model:
                reasons.append(
                    f"{m.model}, the model eval {last.id} evaluated, stopped serving this "
                    f"agent at {iso_ms(m.last_seen_ms)}"
                )
        checks.append(
            RerunCheck(
                subject=subject.subject,
                due=bool(reasons),
                reasons=reasons or ["no model change since the last eval"],
                last_run_id=last.id,
                last_run_model=last.model,
                last_run_started=last.started_at,
                new_models=[m.model for m in newer],
            )
        )
    return checks


def report_dict(report: SwapReport, checks: list[RerunCheck] | None) -> dict[str, Any]:
    """The report as plain JSON-ready data, the same facts the text shows."""

    def model_dict(m: ServedModel) -> dict[str, Any]:
        return {
            "model": m.model,
            "first_seen": iso_ms(m.first_seen_ms),
            "last_seen": iso_ms(m.last_seen_ms),
            "calls": m.calls,
        }

    return {
        "by": report.by,
        "calls_read": report.calls_read,
        "refused_calls": report.refused_calls,
        "unattributed_calls": report.unattributed_calls,
        "untimed_calls": report.untimed_calls,
        "unnamed_calls": report.unnamed_calls,
        "subjects": [
            {
                "subject": s.subject,
                "measured": s.measured,
                "calls": s.calls,
                "swapped": s.swapped,
                "models": [model_dict(m) for m in s.models],
                "new_models": [model_dict(m) for m in s.new_models],
                "gone_models": [model_dict(m) for m in s.gone_models],
            }
            for s in report.subjects
        ],
        "reruns": None
        if checks is None
        else [
            {
                "subject": c.subject,
                "due": c.due,
                "reasons": c.reasons,
                "last_run_id": c.last_run_id,
                "last_run_model": c.last_run_model,
                "last_run_started": c.last_run_started.isoformat() if c.last_run_started else None,
                "new_models": c.new_models,
            }
            for c in checks
        ],
    }
