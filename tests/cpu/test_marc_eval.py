"""CPU unit tests for MARC evaluation suite metrics."""

import pytest

from marc.eval_suite import compute_ece_and_brier, deterministic_constraint_baseline, score_predictions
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
