"""CPU unit tests for MARC extensible schema and deterministic constraint enforcement."""

import pytest

from marc.schema import (
    ConstraintPredicate,
    DecisionRequest,
    MARCDecisionOutput,
    ServiceCandidate,
    WorkflowStep,
    evaluate_candidate_hard_constraints,
    verify_decision_output,
)

pytestmark = pytest.mark.cpu


def _sample_candidates() -> list[ServiceCandidate]:
    return [
        ServiceCandidate(
            service_id="svc_alpha",
            name="Alpha Scraper",
            provider="alpha",
            protocol="x402",
            endpoint_or_command="https://api.example.com/e/alpha",
            description="Paid fast web scraper",
            pricing={"model": "per_request", "unit_cost_usd": 0.05},
            auth={"type": "x402_usdc", "card_required": False},
            trust={
                "ratings": [
                    {"source": "producthunt", "score": 4.8, "scale_max": 5.0, "count": 40, "verified": True},
                    {"source": "reddit_dev", "score": 4.5, "scale_max": 5.0, "count": 12, "verified": False},
                ],
                "historical_success_rate": 0.98,
            },
            attributes={"privacy": "cloud", "compliance": ["soc2"]},
        ),
        ServiceCandidate(
            service_id="svc_beta",
            name="Beta Local CLI",
            provider="beta",
            protocol="cli",
            endpoint_or_command="beta-cli fetch",
            description="Local zero-cost fetcher",
            pricing={"model": "free", "unit_cost_usd": 0.0},
            auth={"type": "none", "card_required": False},
            trust={
                "ratings": [{"source": "github_stars_norm", "score": 4.1, "scale_max": 5.0, "count": 200}],
                "historical_success_rate": 0.89,
            },
            attributes={"privacy": "local_only", "compliance": ["local"]},
        ),
    ]


def test_extensible_hard_constraints_filter_without_hardcoding():
    cands = _sample_candidates()
    constraints = [
        ConstraintPredicate(key="protocol", op="in", value=["x402", "future_proto_v9"], enforcement="hard"),
        ConstraintPredicate(key="trust.rating_by_source.producthunt", op="gte", value=4.5, enforcement="hard"),
        ConstraintPredicate(key="provider", op="not_in", value=["blocked_vendor"], enforcement="hard"),
        ConstraintPredicate(key="pricing.unit_cost_usd", op="lte", value=0.02, enforcement="soft", weight=0.5),
    ]
    assert evaluate_candidate_hard_constraints(cands[0], constraints) == []
    beta_violations = evaluate_candidate_hard_constraints(cands[1], constraints)
    assert len(beta_violations) == 2


def test_counterfactual_budget_and_hallucination_rejected():
    cands = _sample_candidates()
    req = DecisionRequest(
        request_id="req_1",
        intent="Scrape and summarize",
        candidates=cands,
        max_total_budget_usd=0.02,
        structured_constraints=[
            ConstraintPredicate(key="attributes.privacy", op="eq", value="cloud", enforcement="hard"),
        ],
    )
    bad_over_budget = MARCDecisionOutput(
        decision_type="workflow",
        selected_services=["svc_alpha"],
        workflow_steps=[WorkflowStep(step_id="s1", service_id="svc_alpha", estimated_cost_usd=0.05)],
        confidence=0.9,
    )
    ok, violations = verify_decision_output(req, bad_over_budget)
    assert not ok
    assert any(v.constraint_key == "max_total_budget_usd" for v in violations)

    hallucinated = MARCDecisionOutput(decision_type="single", selected_services=["nonexistent"], confidence=0.8)
    ok2, violations2 = verify_decision_output(req, hallucinated)
    assert not ok2
    assert any(v.constraint_key == "candidate_exists" for v in violations2)

    abstain = MARCDecisionOutput(
        decision_type="abstain",
        abstention={"abstained": True, "reason_code": "no_valid_candidate", "unmet_constraints": ["max_total_budget_usd"]},
        confidence=0.95,
    )
    ok3, violations3 = verify_decision_output(req, abstain)
    assert ok3 and violations3 == []
