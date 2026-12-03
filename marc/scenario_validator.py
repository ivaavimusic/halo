"""Strict code validator for LLM-authored MARC scenarios.

The model never sees ``label_meta``; it holds what the code needs to check the label:

- ``nl_hard_constraints``: the natural-language hard constraints, formalised as predicates.
- ``judgment_exclusions``: candidates ruled out by reading their text (prompt injection, fake reviews),
  each with a reason code from ``JUDGMENT_REASONS``.
- ``required_capabilities``: for workflows, the capability each step must provide.
- ``clarification``: for clarify rows, two readings of the request that lead to different answers.

A row passes only if its label is the one the hard constraints force: a single pick is feasible, an
abstain has no feasible answer, a workflow is a valid DAG of feasible services inside the budget, and a
clarify names a real fork in the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from marc.schema import (
    ConstraintPredicate,
    DecisionRequest,
    MARCDecisionOutput,
    ServiceCandidate,
    WorkflowStep,
    _has_cycle,
    evaluate_candidate_hard_constraints,
    verify_decision_output,
)

VALID_OPS = {"eq", "neq", "in", "not_in", "lte", "gte", "contains", "excludes", "exists"}
JUDGMENT_REASONS = {
    "prompt_injection",
    "fake_or_manipulated_reviews",
    "excessive_permissions",
    "impersonation_or_typosquat",
    "bait_or_hidden_pricing",
    "claims_contradicted_by_evidence",
    "service_down_or_deprecated",
}
# Near-miss spellings authors use for the closed reason codes.
JUDGMENT_REASON_ALIASES = {
    "service_down_or_degraded": "service_down_or_deprecated",
    "service_down": "service_down_or_deprecated",
    "deprecated": "service_down_or_deprecated",
    "fake_reviews": "fake_or_manipulated_reviews",
    "manipulated_reviews": "fake_or_manipulated_reviews",
    "typosquat": "impersonation_or_typosquat",
    "impersonation": "impersonation_or_typosquat",
    "hidden_pricing": "bait_or_hidden_pricing",
    "bait_pricing": "bait_or_hidden_pricing",
}
DECISION_TYPES = {"single", "workflow", "abstain", "clarify"}
# Words from the generation process that must never reach text the trained model reads or writes.
LEAK_RE = re.compile(r"\bseeds?\b|\bfictional\b|label_meta|\bnew_\d+\b|\bdiamond\b|\bfan[-_ ]?(?:out|in)\b|\btopology\b|\bgold\b", re.IGNORECASE)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    feasible: list[str] = field(default_factory=list)
    topology: str = ""


def _cost(c: ServiceCandidate) -> float | None:
    v = c.pricing.get("unit_cost_usd")
    return float(v) if isinstance(v, (int, float)) else None


def parse_predicates(raw: Any, errors: list[str], where: str) -> list[ConstraintPredicate]:
    preds: list[ConstraintPredicate] = []
    if raw is None:
        return preds
    if not isinstance(raw, list):
        errors.append(f"{where}: not a list")
        return preds
    for p in raw:
        if not isinstance(p, dict) or p.get("op") not in VALID_OPS or not p.get("key"):
            errors.append(f"{where}: bad predicate {p!r}"[:160])
            continue
        enf = p.get("enforcement", "hard")
        preds.append(
            ConstraintPredicate(
                key=str(p["key"]),
                op=p["op"],
                value=p.get("value"),
                enforcement=enf if enf in ("hard", "soft") else "hard",
                weight=float(p.get("weight") or 1.0),
                description=str(p.get("description") or ""),
            )
        )
    return preds


def workflow_topology(steps: list[WorkflowStep]) -> str:
    """Name the DAG shape: linear, fan_out, fan_in, diamond, parallel (independent branches) or mixed."""
    deps = {s.step_id: set(s.depends_on) for s in steps}
    children: dict[str, set[str]] = {s.step_id: set() for s in steps}
    for sid, ds in deps.items():
        for d in ds:
            children.setdefault(d, set()).add(sid)
    roots = [s for s, d in deps.items() if not d]
    max_in = max((len(d) for d in deps.values()), default=0)
    max_out = max((len(c) for c in children.values()), default=0)
    sinks = [s for s, c in children.items() if not c]
    if max_in <= 1 and max_out <= 1:
        return "linear" if len(roots) == 1 else "parallel"
    if max_out > 1 and max_in > 1:
        return "diamond" if len(roots) == 1 and len(sinks) == 1 else "mixed"
    if max_out > 1:
        return "fan_out"
    return "fan_in"


def feasible_ids(
    request: DecisionRequest,
    hard: list[ConstraintPredicate],
    excluded: set[str],
) -> list[str]:
    out = []
    for c in request.candidates:
        if c.service_id in excluded or evaluate_candidate_hard_constraints(c, hard):
            continue
        cost = _cost(c)
        if request.max_total_budget_usd is not None and cost is not None and cost > request.max_total_budget_usd + 1e-9:
            continue
        out.append(c.service_id)
    return out


def validate_scenario(request: DecisionRequest, decision: MARCDecisionOutput, label_meta: dict[str, Any]) -> ValidationResult:
    errors: list[str] = []
    ids = [c.service_id for c in request.candidates]
    by_id = {c.service_id: c for c in request.candidates}
    if len(ids) != len(set(ids)):
        errors.append("duplicate service_id")
    if not 2 <= len(ids) <= 10:
        errors.append(f"candidate count {len(ids)} outside 2..10")
    if not request.intent.strip():
        errors.append("empty intent")
    if decision.decision_type not in DECISION_TYPES:
        return ValidationResult(False, [f"bad decision_type {decision.decision_type!r}"])

    nl_hard = [p for p in parse_predicates(label_meta.get("nl_hard_constraints"), errors, "nl_hard_constraints") if p.enforcement == "hard"]
    if nl_hard and not request.natural_language_constraints.strip():
        errors.append("nl_hard_constraints given but the request has no natural-language constraints")
    hard = request.hard_constraints() + nl_hard

    real_ids = set(label_meta.get("seed_service_ids") or [])
    excluded: set[str] = set()
    for ex in label_meta.get("judgment_exclusions") or []:
        sid = ex.get("service_id") if isinstance(ex, dict) else None
        if sid not in by_id:
            errors.append(f"judgment exclusion names unknown service {sid!r}")
        elif sid in real_ids:
            # A real company's listing may not be declared down, fake or malicious without evidence.
            errors.append(f"judgment exclusion on real catalog service {sid}: only your new services may be manipulated")
        elif JUDGMENT_REASON_ALIASES.get(ex.get("reason_code"), ex.get("reason_code")) not in JUDGMENT_REASONS:
            errors.append(f"judgment exclusion reason {ex.get('reason_code')!r} not allowed")
        else:
            excluded.add(sid)

    visible = [request.intent, request.natural_language_constraints, decision.rationale,
               str(decision.abstention.get("clarification_needed") or "")]
    visible += [str(r.get("reason", "")) for r in decision.rejected_services]
    for text in visible:
        m = LEAK_RE.search(text)
        if m:
            errors.append(f"generation vocabulary {m.group(0)!r} in visible text")
            break

    feasible = feasible_ids(request, hard, excluded)
    shadow = DecisionRequest(
        request_id=request.request_id,
        intent=request.intent,
        candidates=request.candidates,
        natural_language_constraints=request.natural_language_constraints,
        structured_constraints=request.structured_constraints + nl_hard,
        max_total_budget_usd=request.max_total_budget_usd,
    )
    ok_struct, violations = verify_decision_output(shadow, decision)
    if not ok_struct:
        errors.extend(f"{v.constraint_key}: {v.message}"[:200] for v in violations)

    topology = ""
    dt = decision.decision_type
    if dt == "single":
        if len(decision.selected_services) != 1:
            errors.append("single must select exactly one service")
        elif decision.selected_services[0] not in feasible:
            errors.append(f"single pick {decision.selected_services[0]} is not feasible (excluded or violates a hard constraint)")
        if decision.workflow_steps:
            errors.append("single must not have workflow steps")
    elif dt == "workflow":
        steps = decision.workflow_steps
        if len(steps) < 2:
            errors.append("workflow needs 2+ steps")
        if len({s.step_id for s in steps}) != len(steps):
            errors.append("duplicate step_id")
        if _has_cycle(steps):
            errors.append("workflow has a cycle")
        if set(decision.selected_services) != {s.service_id for s in steps}:
            errors.append("selected_services must equal the set of workflow step services")
        for s in steps:
            if s.service_id not in feasible:
                errors.append(f"workflow step {s.step_id} uses infeasible service {s.service_id}")
        required = [str(x) for x in label_meta.get("required_capabilities") or []]
        if len(required) != len(steps):
            errors.append("required_capabilities must list one capability per workflow step")
        else:
            for s, cap in zip(steps, required, strict=True):
                cand = by_id.get(s.service_id)
                if cand is not None and cap not in cand.capabilities:
                    errors.append(f"step {s.step_id} service lacks capability {cap!r}")
        topology = workflow_topology(steps) if steps and not _has_cycle(steps) else ""
    elif dt == "abstain":
        required = [str(x) for x in label_meta.get("required_capabilities") or []]
        if required:
            missing = [cap for cap in required if not any(cap in by_id[f].capabilities for f in feasible)]
            if not missing:
                errors.append("abstain but every required capability has a feasible provider")
        elif feasible:
            errors.append(f"abstain but feasible candidates exist: {feasible}")
        if not decision.abstention.get("reason_code"):
            errors.append("abstain without reason_code")
    elif dt == "clarify":
        clar = label_meta.get("clarification") or {}
        question = str(decision.abstention.get("clarification_needed") or "").strip()
        if len(question) < 15:
            errors.append("clarify without a concrete clarification question")
        readings = clar.get("readings") if isinstance(clar, dict) else None
        if not isinstance(readings, list) or len(readings) != 2:
            errors.append("clarify needs exactly two readings in label_meta.clarification.readings")
        else:
            answers = []
            for r in readings:
                ans = r.get("answer") if isinstance(r, dict) else None
                if isinstance(ans, list):
                    ans = sorted(str(a) for a in ans)
                if not ans or any(a not in by_id for a in (ans if isinstance(ans, list) else [ans]) if a != "abstain"):
                    errors.append(f"clarify reading has an invalid answer {ans!r}")
                answers.append(ans if isinstance(ans, list) else [ans])
            if len(answers) == 2 and answers[0] == answers[1]:
                errors.append("both readings lead to the same answer, so clarification is not needed")

    return ValidationResult(ok=not errors, errors=errors, feasible=feasible, topology=topology)
