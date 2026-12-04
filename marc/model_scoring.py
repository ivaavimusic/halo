"""Score generated MARC decisions against MARC-eval-unseen rows (pure Python: no torch).

A row is the HuggingFace export (``request_json``, ``expected_decision_json``, ``label_meta_json``). A prediction is
the model's raw text; it is parsed here, and text with no JSON decision counts as invalid (never as an abstain).
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from marc.eval_suite import compute_ece_and_brier
from marc.scenario_validator import feasible_ids, parse_predicates
from marc.schema import (
    ConstraintPredicate,
    DecisionRequest,
    MARCDecisionOutput,
    ServiceCandidate,
    WorkflowStep,
    _has_cycle,
    verify_decision_output,
)

MODES = ("single", "workflow", "abstain", "clarify")
# Appended to the system prompt with --schema-hint so a model that never saw the decision format is scored on its
# decisions, not on guessing key names. The same text goes to every model in a comparison.
SCHEMA_HINT = (
    "\n\nAnswer with this JSON object and nothing else (keys exactly as shown): "
    '{"decision_type": "single|workflow|abstain|clarify", "selected_services": ["<service_id>", ...], '
    '"rejected_services": [{"service_id": "<id>", "reason": "<why>"}], '
    '"workflow_steps": [{"step_id": "s1", "service_id": "<id>", "depends_on": ["<earlier step_id>"]}], '
    '"confidence": <0..1>, "abstention": {"abstained": <true for abstain or clarify>, "reason_code": "<code>", '
    '"unmet_constraints": ["..."], "clarification_needed": "<question, for clarify>"}, "rationale": "<short>"}. '
    "selected_services lists the one pick (single) or every workflow step's service; it is empty for abstain and "
    "clarify. workflow_steps is empty unless decision_type is workflow."
)


def build_request(request: dict[str, Any], request_id: str) -> DecisionRequest:
    return DecisionRequest(
        request_id=request_id,
        intent=request["intent"],
        candidates=[ServiceCandidate(**c) for c in request["candidates"]],
        natural_language_constraints=request.get("natural_language_constraints") or "",
        structured_constraints=[ConstraintPredicate(**c) for c in request.get("structured_constraints") or []],
        max_total_budget_usd=request.get("max_total_budget_usd"),
        context=request.get("context") or {},
    )


def parse_decision(text: str) -> dict[str, Any] | None:
    """The first JSON object after any think block, or None when there is none with a known decision_type."""
    body = text.split("</think>")[-1]
    decoder = json.JSONDecoder()
    start = body.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(body[start:])
        except json.JSONDecodeError:
            start = body.find("{", start + 1)
            continue
        if isinstance(obj, dict) and obj.get("decision_type") in MODES:
            return obj
        start = body.find("{", start + 1)
    return None


def _to_decision(d: dict[str, Any]) -> MARCDecisionOutput:
    steps = []
    for s in d.get("workflow_steps") or []:
        if isinstance(s, dict) and s.get("step_id") is not None and s.get("service_id") is not None:
            steps.append(
                WorkflowStep(
                    step_id=str(s["step_id"]),
                    service_id=str(s["service_id"]),
                    depends_on=[str(x) for x in s.get("depends_on") or []],
                )
            )
    try:
        confidence = min(1.0, max(0.0, float(d.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    abstention = d.get("abstention") if isinstance(d.get("abstention"), dict) else {}
    return MARCDecisionOutput(
        decision_type=d["decision_type"],
        selected_services=[str(x) for x in d.get("selected_services") or []],
        workflow_steps=steps,
        confidence=confidence,
        abstention=abstention,
    )


def decision_signature(d: MARCDecisionOutput) -> tuple:
    """What exact match compares: the mode, the chosen services, and the workflow's edges named by service."""
    svc_of = {s.step_id: s.service_id for s in d.workflow_steps}
    edges = frozenset((svc_of.get(dep, dep), s.service_id) for s in d.workflow_steps for dep in s.depends_on)
    services = frozenset(d.selected_services) | frozenset(s.service_id for s in d.workflow_steps)
    if d.decision_type in ("abstain", "clarify"):
        return (d.decision_type,)
    return (d.decision_type, services, edges if d.decision_type == "workflow" else frozenset())


def hard_violation(row: dict[str, Any], decision: MARCDecisionOutput) -> bool:
    """True when the decision selects a service the hard constraints (structured, formalised natural-language,
    judgment exclusions, budget) rule out, or a service that is not a candidate."""
    if decision.decision_type in ("abstain", "clarify"):
        return bool(decision.selected_services or decision.workflow_steps)
    request = build_request(json.loads(row["request_json"]), row["id"])
    meta = json.loads(row.get("label_meta_json") or "{}")
    nl_hard = [p for p in parse_predicates(meta.get("nl_hard_constraints"), [], "nl") if p.enforcement == "hard"]
    excluded = {
        e["service_id"] for e in meta.get("judgment_exclusions") or [] if isinstance(e, dict) and e.get("service_id")
    }
    feasible = set(feasible_ids(request, request.hard_constraints() + nl_hard, excluded))
    picked = set(decision.selected_services) | {s.service_id for s in decision.workflow_steps}
    if not picked or not picked <= feasible:
        return True
    shadow = DecisionRequest(
        request_id=request.request_id,
        intent=request.intent,
        candidates=request.candidates,
        natural_language_constraints=request.natural_language_constraints,
        structured_constraints=request.structured_constraints + nl_hard,
        max_total_budget_usd=request.max_total_budget_usd,
    )
    ok, _ = verify_decision_output(shadow, decision)
    return not ok


def valid_workflow(row: dict[str, Any], decision: MARCDecisionOutput) -> bool:
    """A workflow that does the job even if it differs from the reference: 2+ steps, acyclic, only feasible services
    (hard constraints, judged exclusions, budget), every required capability covered, and every ordering the
    reference imposes kept (if capability A feeds B there, a step providing A reaches a step providing B)."""
    steps = decision.workflow_steps
    if decision.decision_type != "workflow" or len(steps) < 2 or _has_cycle(steps) or hard_violation(row, decision):
        return False
    request = json.loads(row["request_json"])
    caps = {c["service_id"]: set(c.get("capabilities") or []) for c in request["candidates"]}
    required = [str(x) for x in json.loads(row.get("label_meta_json") or "{}").get("required_capabilities") or []]
    providers = {cap: [s.step_id for s in steps if cap in caps.get(s.service_id, set())] for cap in required}
    if any(not v for v in providers.values()):
        return False
    children: dict[str, set[str]] = {s.step_id: set() for s in steps}
    for s in steps:
        for d in s.depends_on:
            children.setdefault(d, set()).add(s.step_id)

    def reaches(a: str, b: str) -> bool:
        seen, stack = set(), [a]
        while stack:
            node = stack.pop()
            if node == b:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(children.get(node, ()))
        return False

    gold = _to_decision(json.loads(row["expected_decision_json"]))
    if len(required) == len(gold.workflow_steps):
        cap_of = {s.step_id: required[i] for i, s in enumerate(gold.workflow_steps)}
        for s in gold.workflow_steps:
            for d in s.depends_on:
                a, b = cap_of.get(d), cap_of[s.step_id]
                if a and a != b and not any(reaches(x, y) for x in providers[a] for y in providers[b] if x != y):
                    return False
    return True


def _precision_recall(pred: list[str], gold: list[str], mode: str) -> tuple[float, float]:
    tp = sum(p == mode and g == mode for p, g in zip(pred, gold, strict=True))
    return tp / max(1, sum(p == mode for p in pred)), tp / max(1, sum(g == mode for g in gold))


def auroc(scores: list[float], labels: list[int]) -> float | None:
    """Probability that a correct row scores above a wrong one (ties count half); None with one class only."""
    pos = sorted(s for s, y in zip(scores, labels, strict=True) if y)
    neg = sorted(s for s, y in zip(scores, labels, strict=True) if not y)
    if not pos or not neg:
        return None
    wins, j, k = 0.0, 0, 0
    for p in pos:
        while j < len(neg) and neg[j] < p:
            j += 1
        k = j
        while k < len(neg) and neg[k] == p:
            k += 1
        wins += j + 0.5 * (k - j)
    return round(wins / (len(pos) * len(neg)), 4)


DECISION_FIELDS_RE = re.compile(r'"decision_type"\s*:\s*"[^"]*"|"selected_services"\s*:\s*\[[^\]]*\]')


def decision_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the decision-defining values (mode and chosen services) in a generated decision."""
    start = text.rfind("</think>")
    start = 0 if start < 0 else start
    return [(m.start(), m.end()) for m in DECISION_FIELDS_RE.finditer(text, start)][:2]


def score(
    rows: list[dict[str, Any]], outputs: dict[str, str], token_confidence: dict[str, float] | None = None
) -> dict[str, Any]:
    """Metrics over ``rows`` given each row id's raw model text. ``token_confidence`` (the probability the model gave
    its own decision fields) is scored for calibration beside the stated ``confidence``."""
    gold_modes, pred_modes, correct, confidences, token_conf = [], [], [], [], []
    wf_valid = wf_valid_not_exact = 0
    per_mode: dict[str, list[int]] = {m: [] for m in MODES}
    violations = picks = valid = 0
    for row in rows:
        gold = _to_decision(json.loads(row["expected_decision_json"]))
        parsed = parse_decision(outputs.get(row["id"], ""))
        if parsed is None:
            pred, mode = None, "invalid"
        else:
            valid += 1
            pred, mode = _to_decision(parsed), parsed["decision_type"]
        ok = pred is not None and decision_signature(pred) == decision_signature(gold)
        if pred is not None and pred.decision_type in ("single", "workflow"):
            picks += 1
            if hard_violation(row, pred):
                violations += 1
                ok = False
        if gold.decision_type == "workflow" and pred is not None and valid_workflow(row, pred):
            wf_valid += 1
            wf_valid_not_exact += int(not ok)
        gold_modes.append(gold.decision_type)
        pred_modes.append(mode)
        correct.append(int(ok))
        per_mode[gold.decision_type].append(int(ok))
        confidences.append(pred.confidence if pred is not None else 0.0)
        token_conf.append((token_confidence or {}).get(row["id"], 0.0) if pred is not None else 0.0)
    n = len(rows)
    ece, brier = compute_ece_and_brier(confidences, correct)
    out: dict[str, Any] = {
        "rows": n,
        "exact_match": round(sum(correct) / n, 4),
        "valid_json_rate": round(valid / n, 4),
        "hard_violation_rate": round(violations / n, 4),
        "hard_violation_rate_of_picks": round(violations / max(1, picks), 4),
    }
    for m in MODES:
        out[f"exact_match_{m}"] = round(sum(per_mode[m]) / max(1, len(per_mode[m])), 4)
    n_wf = max(1, len(per_mode["workflow"]))
    out["valid_workflow_rate"] = round(wf_valid / n_wf, 4)
    out["workflow_misses_valid_but_different"] = wf_valid_not_exact
    out["workflow_misses"] = len(per_mode["workflow"]) - sum(per_mode["workflow"])
    for m in ("abstain", "clarify"):
        p, r = _precision_recall(pred_modes, gold_modes, m)
        out[f"{m}_precision"], out[f"{m}_recall"] = round(p, 4), round(r, 4)
    out["ece"], out["brier"] = ece, brier
    out["confidence_auroc"] = auroc(confidences, correct)
    if token_confidence is not None:
        out["token_ece"], out["token_brier"] = compute_ece_and_brier(token_conf, correct)
        out["token_confidence_auroc"] = auroc(token_conf, correct)
    return out


def with_schema_hint(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The system and user turns with SCHEMA_HINT appended to the system prompt."""
    return [{**messages[0], "content": messages[0]["content"] + SCHEMA_HINT}, messages[1]]


def permuted_row(row: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """The same request with its candidates in another order: the decision must not change."""
    request = json.loads(row["request_json"])
    order = list(range(len(request["candidates"])))
    while len(order) > 1 and order == sorted(order):
        rng.shuffle(order)
    request["candidates"] = [request["candidates"][i] for i in order]
    messages = [dict(m) for m in row["messages"]]
    messages[1]["content"] = json.dumps(request, ensure_ascii=False)
    return {**row, "request_json": json.dumps(request, ensure_ascii=False), "messages": messages}


def permutation_consistency(
    rows: list[dict[str, Any]], original: dict[str, str], permuted: dict[str, str]
) -> dict[str, Any]:
    """Share of rows whose decision is identical under a candidate reordering, and identical and correct."""
    same = same_correct = 0
    for row in rows:
        a, b = parse_decision(original.get(row["id"], "")), parse_decision(permuted.get(row["id"], ""))
        if a is None or b is None:
            continue
        sa, sb = decision_signature(_to_decision(a)), decision_signature(_to_decision(b))
        if sa == sb:
            same += 1
            if sa == decision_signature(_to_decision(json.loads(row["expected_decision_json"]))):
                same_correct += 1
    n = max(1, len(rows))
    return {"rows": len(rows), "consistency": round(same / n, 4), "consistent_and_correct": round(same_correct / n, 4)}
