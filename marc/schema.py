"""Extensible protocol-agnostic service, constraint, and decision schemas for MARC.

Hard constraints are verified deterministically outside the model. Soft preferences
guide learned trade-off reasoning. No protocol, marketplace, or reputation source
is hardcoded into the schema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Enforcement = Literal["hard", "soft"]
ConstraintOp = Literal["eq", "neq", "in", "not_in", "lte", "gte", "contains", "excludes", "exists"]
DecisionType = Literal["single", "workflow", "abstain", "clarify"]


def _resolve_path(obj: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a dot-separated key path across nested dicts, including keyed ratings."""
    if path.startswith("trust.rating_by_source."):
        source_name = path[len("trust.rating_by_source.") :]
        ratings = obj.get("trust", {}).get("ratings", [])
        matching = [r.get("score") for r in ratings if r.get("source") == source_name and r.get("score") is not None]
        return (True, max(matching)) if matching else (False, None)

    if path == "trust.max_rating":
        ratings = obj.get("trust", {}).get("ratings", [])
        scores = [r.get("score") for r in ratings if r.get("score") is not None]
        return (True, max(scores)) if scores else (False, None)

    if path == "trust.sources":
        ratings = obj.get("trust", {}).get("ratings", [])
        return True, [r.get("source") for r in ratings if r.get("source")]

    cur: Any = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            attributes = obj.get("attributes", {})
            if path in attributes:
                return True, attributes[path]
            return False, None
    return True, cur


def _check_op(actual: Any, op: ConstraintOp, expected: Any) -> bool:
    if op == "exists":
        present = actual is not None and actual != "" and actual != []
        return present if bool(expected) else not present
    if actual is None:
        return False
    if op == "eq":
        return actual == expected
    if op == "neq":
        return actual != expected
    if op == "in":
        return actual in expected if isinstance(expected, (list, tuple, set)) else False
    if op == "not_in":
        return actual not in expected if isinstance(expected, (list, tuple, set)) else True
    if op in ("lte", "gte"):
        # A non-numeric value on either side cannot satisfy a numeric bound: a violation, not a crash.
        try:
            a, e = float(actual), float(expected)
        except (TypeError, ValueError):
            return False
        return a <= e if op == "lte" else a >= e
    if op == "contains":
        if isinstance(actual, (list, tuple, set)):
            return expected in actual
        if isinstance(actual, str):
            return str(expected).lower() in actual.lower()
        return False
    if op == "excludes":
        if isinstance(actual, (list, tuple, set)):
            if isinstance(expected, (list, tuple, set)):
                return not any(item in actual for item in expected)
            return expected not in actual
        if isinstance(actual, str):
            return str(expected).lower() not in actual.lower()
        return True
    raise ValueError(f"Unsupported constraint op: {op}")


@dataclass
class RatingSignal:
    """Rating or reputation signal from an arbitrary external or on-chain source."""

    source: str
    score: float | None = None
    scale_max: float = 5.0
    count: int = 0
    verified: bool = False
    freshness_days: int | None = None
    notes: str = ""


@dataclass
class ServiceCandidate:
    """Protocol-agnostic representation of any dynamically supplied service or tool."""

    service_id: str
    name: str
    provider: str
    protocol: str
    endpoint_or_command: str
    description: str
    categories: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    auth: dict[str, Any] = field(default_factory=dict)
    pricing: dict[str, Any] = field(default_factory=dict)
    trust: dict[str, Any] = field(default_factory=dict)
    real_world_profile: dict[str, Any] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConstraintPredicate:
    """Extensible constraint or preference predicate without hardcoded protocols/providers."""

    key: str
    op: ConstraintOp
    value: Any
    enforcement: Enforcement = "hard"
    weight: float = 1.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionRequest:
    """Input contract supplied dynamically to MARC at inference time."""

    request_id: str
    intent: str
    candidates: list[ServiceCandidate]
    natural_language_constraints: str = ""
    structured_constraints: list[ConstraintPredicate] = field(default_factory=list)
    max_total_budget_usd: float | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def hard_constraints(self) -> list[ConstraintPredicate]:
        return [c for c in self.structured_constraints if c.enforcement == "hard"]

    def soft_preferences(self) -> list[ConstraintPredicate]:
        return [c for c in self.structured_constraints if c.enforcement == "soft"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "intent": self.intent,
            "candidates": [c.to_dict() for c in self.candidates],
            "natural_language_constraints": self.natural_language_constraints,
            "structured_constraints": [c.to_dict() for c in self.structured_constraints],
            "max_total_budget_usd": self.max_total_budget_usd,
            "context": self.context,
        }


@dataclass
class WorkflowStep:
    """Single step in a composed multi-service workflow DAG."""

    step_id: str
    service_id: str
    depends_on: list[str] = field(default_factory=list)
    input_mapping: dict[str, Any] = field(default_factory=dict)
    output_key: str = ""
    estimated_cost_usd: float = 0.0


@dataclass
class ConstraintViolation:
    """Deterministic constraint check failure."""

    scope: str
    constraint_key: str
    message: str


@dataclass
class MARCDecisionOutput:
    """Structured decision contract produced by MARC."""

    decision_type: DecisionType
    selected_services: list[str] = field(default_factory=list)
    rejected_services: list[dict[str, Any]] = field(default_factory=list)
    workflow_steps: list[WorkflowStep] = field(default_factory=list)
    confidence: float = 0.0
    abstention: dict[str, Any] = field(
        default_factory=lambda: {"abstained": False, "reason_code": "", "unmet_constraints": []}
    )
    evidence_refs: list[str] = field(default_factory=list)
    preference_tradeoffs: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_type": self.decision_type,
            "selected_services": self.selected_services,
            "rejected_services": self.rejected_services,
            "workflow_steps": [asdict(s) for s in self.workflow_steps],
            "confidence": self.confidence,
            "abstention": self.abstention,
            "evidence_refs": self.evidence_refs,
            "preference_tradeoffs": self.preference_tradeoffs,
            "rationale": self.rationale,
        }


def evaluate_candidate_hard_constraints(
    candidate: ServiceCandidate,
    constraints: list[ConstraintPredicate],
) -> list[ConstraintViolation]:
    """Deterministically verify all candidate-level hard constraints."""
    payload = candidate.to_dict()
    violations: list[ConstraintViolation] = []
    for pred in constraints:
        if pred.enforcement != "hard" or pred.key.startswith("workflow."):
            continue
        found, actual = _resolve_path(payload, pred.key)
        if not found:
            if pred.op == "exists" and not bool(pred.value):
                continue
            violations.append(
                ConstraintViolation(
                    scope=candidate.service_id,
                    constraint_key=pred.key,
                    message=f"missing required attribute '{pred.key}' for op '{pred.op}'",
                )
            )
            continue
        if not _check_op(actual, pred.op, pred.value):
            violations.append(
                ConstraintViolation(
                    scope=candidate.service_id,
                    constraint_key=pred.key,
                    message=f"{pred.key}={actual!r} failed {pred.op} {pred.value!r}",
                )
            )
    return violations


def _has_cycle(steps: list[WorkflowStep]) -> bool:
    adj = {s.step_id: list(s.depends_on) for s in steps}
    state: dict[str, int] = {}

    def dfs(node: str) -> bool:
        mark = state.get(node, 0)
        if mark == 1:
            return True
        if mark == 2:
            return False
        state[node] = 1
        for dep in adj.get(node, []):
            if dep in adj and dfs(dep):
                return True
        state[node] = 2
        return False

    return any(dfs(step_id) for step_id in adj)


def verify_decision_output(
    request: DecisionRequest,
    decision: MARCDecisionOutput,
) -> tuple[bool, list[ConstraintViolation]]:
    """Deterministically enforce hard constraints, hallucination checks, and DAG validity."""
    violations: list[ConstraintViolation] = []
    by_id = {c.service_id: c for c in request.candidates}
    hard = request.hard_constraints()

    if decision.decision_type in ("abstain", "clarify"):
        if decision.selected_services or decision.workflow_steps:
            violations.append(
                ConstraintViolation(
                    scope="decision",
                    constraint_key="decision_type",
                    message="abstain/clarify decision must not select services or workflow steps",
                )
            )
        return len(violations) == 0, violations

    if not decision.selected_services:
        violations.append(
            ConstraintViolation(
                scope="decision",
                constraint_key="selected_services",
                message="non-abstaining decision must select at least one service",
            )
        )
        return False, violations

    total_cost = 0.0
    for sid in decision.selected_services:
        cand = by_id.get(sid)
        if cand is None:
            violations.append(
                ConstraintViolation(
                    scope=sid,
                    constraint_key="candidate_exists",
                    message=f"hallucinated service_id '{sid}' not in request candidates",
                )
            )
            continue
        violations.extend(evaluate_candidate_hard_constraints(cand, hard))
        if not decision.workflow_steps:
            cost = cand.pricing.get("unit_cost_usd")
            if isinstance(cost, (int, float)):
                total_cost += float(cost)

    if decision.workflow_steps:
        step_ids = {s.step_id for s in decision.workflow_steps}
        total_cost = 0.0
        for step in decision.workflow_steps:
            cand = by_id.get(step.service_id)
            if cand is None:
                violations.append(
                    ConstraintViolation(
                        scope=step.step_id,
                        constraint_key="candidate_exists",
                        message=f"hallucinated workflow service_id '{step.service_id}'",
                    )
                )
            elif step.service_id not in decision.selected_services:
                violations.append(
                    ConstraintViolation(
                        scope=step.step_id,
                        constraint_key="selected_services",
                        message=f"workflow step service '{step.service_id}' missing from selected_services",
                    )
                )
            for dep in step.depends_on:
                if dep not in step_ids:
                    violations.append(
                        ConstraintViolation(
                            scope=step.step_id,
                            constraint_key="workflow.depends_on",
                            message=f"unknown dependency '{dep}'",
                        )
                    )
            step_cost = step.estimated_cost_usd
            if step_cost == 0.0 and cand is not None:
                cand_cost = cand.pricing.get("unit_cost_usd")
                if isinstance(cand_cost, (int, float)):
                    step_cost = float(cand_cost)
            total_cost += float(step_cost)
        if _has_cycle(decision.workflow_steps):
            violations.append(
                ConstraintViolation(
                    scope="workflow",
                    constraint_key="workflow.acyclic",
                    message="workflow_steps contain a dependency cycle",
                )
            )

    if request.max_total_budget_usd is not None and total_cost > request.max_total_budget_usd + 1e-9:
        violations.append(
            ConstraintViolation(
                scope="workflow",
                constraint_key="max_total_budget_usd",
                message=f"total cost ${total_cost:.4f} exceeds hard budget ${request.max_total_budget_usd:.4f}",
            )
        )

    return len(violations) == 0, violations
