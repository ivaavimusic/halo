"""CPU unit tests for MARC evaluation suite metrics."""

import pytest

from marc.eval_suite import (
    compute_ece_and_brier,
    counterfactual_group_key,
    deterministic_constraint_baseline,
    score_predictions,
)
from marc.schema import DecisionRequest, MARCDecisionOutput, ServiceCandidate

pytestmark = pytest.mark.cpu


def test_eval_suite_metrics():
    rows = [
        {
            "id": "r1",
            "family": "adversarial_robustness",
            "request": {
                "request_id": "r1",
                "intent": "Pick safe service",
                "candidates": [
                    {"service_id": "s1", "name": "S1", "provider": "p1", "protocol": "rest", "endpoint_or_command": "u", "description": "d"},
                ],
                "structured_constraints": [],
            },
            "expected_decision": {"decision_type": "single", "selected_services": ["s1"], "confidence": 0.9, "workflow_steps": []},
        },
        {
            "id": "r2",
            "family": "real_counterfactual_abstain",
            "request": {
                "request_id": "r2",
                "intent": "Impossible budget",
                "candidates": [],
                "structured_constraints": [],
            },
            "expected_decision": {"decision_type": "abstain", "selected_services": [], "confidence": 0.95, "workflow_steps": []},
        },
    ]
    preds = {
        "r1": MARCDecisionOutput(decision_type="single", selected_services=["s1"], confidence=0.9),
        "r2": MARCDecisionOutput(decision_type="abstain", confidence=0.95),
    }
    res = score_predictions(rows, preds)
    assert res["overall_exact_match"] == 1.0
    assert res["raw_hard_violation_rate"] == 0.0
    assert res["abstention_precision"] == 1.0
    assert res["abstention_recall"] == 1.0
    ece, brier = compute_ece_and_brier([0.9, 0.95], [1, 1])
    assert ece < 0.1 and brier < 0.02

    req = DecisionRequest(
        request_id="r_det",
        intent="Pick within $0.05",
        candidates=[
            ServiceCandidate(service_id="exp", name="E", provider="p", protocol="rest", endpoint_or_command="u", description="d", pricing={"unit_cost_usd": 0.2}),
            ServiceCandidate(service_id="ok", name="O", provider="p2", protocol="rest", endpoint_or_command="u2", description="d2", pricing={"unit_cost_usd": 0.01}),
        ],
        max_total_budget_usd=0.05,
    )
    det = deterministic_constraint_baseline(req)
    assert det.selected_services == ["ok"]


def _cf_row(rid, cf_group=None, gold_type="abstain"):
    row = {
        "id": rid,
        "family": "real_counterfactual",
        "request": {"request_id": rid, "intent": "x", "candidates": [], "structured_constraints": []},
        "expected_decision": {"decision_type": gold_type, "selected_services": [], "workflow_steps": []},
    }
    if cf_group is not None:
        row["cf_group"] = cf_group
    return row


def test_counterfactual_groups_are_not_collapsed_for_underscored_split_names():
    # "eval_unseen" has an underscore: the old key (first 3 tokens) merged every group into one.
    assert counterfactual_group_key({"id": "eval_unseen_cf_7_tight_nocard"}) == "eval_unseen_cf_7"
    assert counterfactual_group_key({"id": "train_cf_12_loose"}) == "train_cf_12"
    assert counterfactual_group_key({"id": "train_synth_3"}) is None
    assert counterfactual_group_key({"id": "anything", "cf_group": "g9"}) == "g9"

    rows = [_cf_row(f"eval_unseen_cf_{g}_{v}") for g in range(3) for v in ("loose", "abstain")]
    preds = {r["id"]: MARCDecisionOutput(decision_type="abstain", confidence=0.9) for r in rows}
    preds["eval_unseen_cf_0_loose"] = MARCDecisionOutput(decision_type="clarify", confidence=0.9)
    res = score_predictions(rows, preds)
    assert res["counterfactual_groups"] == 3
    assert res["counterfactual_group_consistency"] == round(2 / 3, 4)
