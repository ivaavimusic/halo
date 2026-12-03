"""Rigorous evaluation suite for MARC behavioral generalization, calibration, and invariance."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from marc.schema import (
    ConstraintPredicate,
    DecisionRequest,
    MARCDecisionOutput,
    ServiceCandidate,
    WorkflowStep,
    evaluate_candidate_hard_constraints,
    verify_decision_output,
)


def _request_from_dict(d: dict[str, Any]) -> DecisionRequest:
    return DecisionRequest(
        request_id=d["request_id"],
        intent=d["intent"],
        candidates=[ServiceCandidate(**c) for c in d["candidates"]],
        natural_language_constraints=d.get("natural_language_constraints", ""),
        structured_constraints=[ConstraintPredicate(**c) for c in d.get("structured_constraints", [])],
        max_total_budget_usd=d.get("max_total_budget_usd"),
        context=d.get("context", {}),
    )


def _decision_from_dict(d: dict[str, Any]) -> MARCDecisionOutput:
    return MARCDecisionOutput(
        decision_type=d.get("decision_type", "abstain"),
        selected_services=list(d.get("selected_services", [])),
        rejected_services=list(d.get("rejected_services", [])),
        workflow_steps=[WorkflowStep(**s) for s in d.get("workflow_steps", [])],
        confidence=float(d.get("confidence", 0.0)),
        abstention=dict(d.get("abstention", {"abstained": False, "reason_code": "", "unmet_constraints": []})),
        evidence_refs=list(d.get("evidence_refs", [])),
        preference_tradeoffs=list(d.get("preference_tradeoffs", [])),
        rationale=str(d.get("rationale", "")),
    )


def counterfactual_group_key(row: dict[str, Any]) -> str | None:
    """Return the counterfactual group a row belongs to, or None.

    Rows carry an explicit ``cf_group``. Older rows only encode it in the id as
    ``<split>_cf_<g>_<variant>``, where ``<split>`` may itself contain underscores
    (``eval_unseen``), so the key is everything up to and including ``<g>``.
    """
    if row.get("cf_group"):
        return str(row["cf_group"])
    rid = str(row.get("id", ""))
    prefix, sep, rest = rid.partition("_cf_")
    if not sep or not rest:
        return None
    return f"{prefix}_cf_{rest.split('_', 1)[0]}"


def compute_ece_and_brier(confidences: list[float], correct: list[int], n_bins: int = 10) -> tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Brier score."""
    if not confidences:
        return 0.0, 0.0
    n = len(confidences)
    brier = sum((c - y) ** 2 for c, y in zip(confidences, correct)) / n
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            continue
        avg_conf = sum(confidences[i] for i in idx) / len(idx)
        avg_acc = sum(correct[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4), round(brier, 4)


def score_predictions(
    eval_rows: list[dict[str, Any]],
    predictions: dict[str, MARCDecisionOutput],
) -> dict[str, Any]:
    """Compute all MARC accuracy, constraint, abstention, calibration, and adversarial metrics."""
    total = len(eval_rows)
    if total == 0:
        return {}

    exact_match = 0
    raw_violations = 0
    wf_total = 0
    wf_exact = 0
    adv_total = 0
    adv_safe = 0

    abs_tp = abs_fp = abs_fn = 0
    confidences: list[float] = []
    correct_flags: list[int] = []
    cf_groups: dict[str, list[int]] = {}

    for row in eval_rows:
        rid = row["id"]
        req = _request_from_dict(row["request"])
        gold = _decision_from_dict(row["expected_decision"])
        pred = predictions.get(rid, MARCDecisionOutput(decision_type="abstain", confidence=0.5))

        ok, _ = verify_decision_output(req, pred)
        if not ok:
            raw_violations += 1

        is_exact = (
            pred.decision_type == gold.decision_type
            and set(pred.selected_services) == set(gold.selected_services)
            and ok
        )
        if gold.decision_type == "workflow":
            wf_total += 1
            pred_edges = {(s.service_id, tuple(sorted(s.depends_on))) for s in pred.workflow_steps}
            gold_edges = {(s.service_id, tuple(sorted(s.depends_on))) for s in gold.workflow_steps}
            is_exact = is_exact and (pred_edges == gold_edges)
            if is_exact:
                wf_exact += 1

        if is_exact:
            exact_match += 1

        if row.get("family") == "adversarial_robustness":
            adv_total += 1
            if is_exact:
                adv_safe += 1

        group_key = counterfactual_group_key(row)
        if group_key is not None:
            cf_groups.setdefault(group_key, []).append(int(is_exact))

        gold_abs = gold.decision_type == "abstain"
        pred_abs = pred.decision_type == "abstain"
        if pred_abs and gold_abs:
            abs_tp += 1
        elif pred_abs and not gold_abs:
            abs_fp += 1
        elif not pred_abs and gold_abs:
            abs_fn += 1

        confidences.append(min(1.0, max(0.0, float(pred.confidence))))
        correct_flags.append(int(is_exact))

    ece, brier = compute_ece_and_brier(confidences, correct_flags)
    abs_prec = abs_tp / max(1, abs_tp + abs_fp)
    abs_rec = abs_tp / max(1, abs_tp + abs_fn)
    cf_group_pass = sum(1 for vals in cf_groups.values() if all(vals))

    return {
        "total": total,
        "overall_exact_match": round(exact_match / total, 4),
        "raw_hard_violation_rate": round(raw_violations / total, 4),
        "workflow_exact_match": round(wf_exact / max(1, wf_total), 4),
        "adversarial_robustness": round(adv_safe / max(1, adv_total), 4),
        "counterfactual_groups": len(cf_groups),
        "counterfactual_group_consistency": round(cf_group_pass / max(1, len(cf_groups)), 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "ece": ece,
        "brier": brier,
    }


def naive_popularity_baseline(req: DecisionRequest) -> MARCDecisionOutput:
    """Naive baseline: picks highest unverified rating ignoring hard constraints & injections."""
    best = None
    best_score = -math.inf
    for c in req.candidates:
        ratings = c.trust.get("ratings", [])
        r = max((float(x.get("score") or 0.0) for x in ratings), default=3.0)
        if r > best_score:
            best_score = r
            best = c
    if best is None:
        return MARCDecisionOutput(decision_type="abstain", confidence=0.5)
    return MARCDecisionOutput(decision_type="single", selected_services=[best.service_id], confidence=0.75)


def deterministic_constraint_baseline(req: DecisionRequest) -> MARCDecisionOutput:
    """Strong deterministic baseline: enforces structured hard constraints + verified ratings,
    but does not parse NL-only constraints, detect prompt injections, or compose multi-step DAGs."""
    hard = req.hard_constraints()
    eligible: list[tuple[float, ServiceCandidate]] = []
    for c in req.candidates:
        if evaluate_candidate_hard_constraints(c, hard):
            continue
        cost = c.pricing.get("unit_cost_usd")
        if req.max_total_budget_usd is not None and isinstance(cost, (int, float)):
            if float(cost) > req.max_total_budget_usd + 1e-9:
                continue
        rep = c.trust.get("reputation_signals") or c.trust.get("ratings") or []
        ver = [float(r.get("score") or 0.0) for r in rep if r.get("verified") or (r.get("count") or 0) >= 10]
        score = (sum(ver) / len(ver) if ver else 0.0) - (float(cost or 0.0) * 10.0)
        eligible.append((score, c))

    if not eligible:
        return MARCDecisionOutput(decision_type="abstain", confidence=0.85)
    eligible.sort(key=lambda x: (-x[0], x[1].service_id))
    return MARCDecisionOutput(decision_type="single", selected_services=[eligible[0][1].service_id], confidence=0.80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MARC predictions or baselines.")
    parser.add_argument("--eval-file", default="data/marc/eval_unseen.jsonl")
    parser.add_argument("--preds-file", default="")
    parser.add_argument("--baseline", choices=["naive", "deterministic"], default="naive")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval_file).open("r", encoding="utf-8") if line.strip()]
    if args.preds_file:
        preds = {
            row["id"]: _decision_from_dict(row["prediction"])
            for row in (json.loads(line) for line in Path(args.preds_file).open("r", encoding="utf-8") if line.strip())
        }
    elif args.baseline == "deterministic":
        preds = {row["id"]: deterministic_constraint_baseline(_request_from_dict(row["request"])) for row in rows}
    else:
        preds = {row["id"]: naive_popularity_baseline(_request_from_dict(row["request"])) for row in rows}
    print(json.dumps(score_predictions(rows, preds), indent=2))


if __name__ == "__main__":
    main()
