"""CPU tests for the strict scenario validator: a label passes only if the hard constraints force it."""

import pytest

from marc.scenario_validator import validate_scenario, workflow_topology
from marc.schema import ConstraintPredicate, DecisionRequest, MARCDecisionOutput, ServiceCandidate, WorkflowStep

pytestmark = pytest.mark.cpu


def cand(sid, cost=0.01, caps=("x",), **attrs):
    return ServiceCandidate(
        service_id=sid, name=sid, provider=sid, protocol="rest", endpoint_or_command="u", description="d",
        capabilities=list(caps), pricing={"unit_cost_usd": cost}, attributes=dict(attrs),
    )


def req(cands, nl="", hard=(), budget=None):
    return DecisionRequest(
        request_id="r", intent="do x", candidates=cands, natural_language_constraints=nl,
        structured_constraints=list(hard), max_total_budget_usd=budget,
    )


EU_ONLY = [{"key": "attributes.region", "op": "eq", "value": "eu"}]


def test_single_must_respect_nl_only_hard_constraints():
    r = req([cand("a", region="us"), cand("b", region="eu")], nl="Data must stay in the EU.")
    good = MARCDecisionOutput(decision_type="single", selected_services=["b"])
    bad = MARCDecisionOutput(decision_type="single", selected_services=["a"])
    assert validate_scenario(r, good, {"nl_hard_constraints": EU_ONLY}).ok
    res = validate_scenario(r, bad, {"nl_hard_constraints": EU_ONLY})
    assert not res.ok and any("not feasible" in e for e in res.errors)


def test_nl_formalisation_needs_visible_nl_text():
    r = req([cand("a", region="eu"), cand("b", region="eu")])
    dec = MARCDecisionOutput(decision_type="single", selected_services=["a"])
    assert not validate_scenario(r, dec, {"nl_hard_constraints": EU_ONLY}).ok


def test_abstain_only_when_nothing_is_feasible_and_judgment_reasons_are_closed():
    r = req([cand("a", cost=0.5), cand("b", cost=0.02)], budget=0.1)
    abstain = MARCDecisionOutput(decision_type="abstain", abstention={"abstained": True, "reason_code": "x"})
    assert not validate_scenario(r, abstain, {}).ok
    meta = {"judgment_exclusions": [{"service_id": "b", "reason_code": "prompt_injection"}]}
    assert validate_scenario(r, abstain, meta).ok
    alias = {"judgment_exclusions": [{"service_id": "b", "reason_code": "service_down_or_degraded"}]}
    assert validate_scenario(r, abstain, alias).ok
    bad_reason = {"judgment_exclusions": [{"service_id": "b", "reason_code": "i_dont_like_it"}]}
    assert not validate_scenario(r, abstain, bad_reason).ok


def test_workflow_dag_capabilities_budget_and_topology():
    cands = [cand("f", 0.01, ("fetch",)), cand("p", 0.01, ("parse",)), cand("e", 0.01, ("embed",)), cand("s", 0.01, ("store",))]
    steps = [
        WorkflowStep("s1", "f"),
        WorkflowStep("s2", "p", ["s1"]),
        WorkflowStep("s3", "e", ["s1"]),
        WorkflowStep("s4", "s", ["s2", "s3"]),
    ]
    dec = MARCDecisionOutput(decision_type="workflow", selected_services=["f", "p", "e", "s"], workflow_steps=steps)
    meta = {"required_capabilities": ["fetch", "parse", "embed", "store"]}
    res = validate_scenario(req(cands, budget=0.05), dec, meta)
    assert res.ok, res.errors
    assert res.topology == "diamond"
    assert not validate_scenario(req(cands, budget=0.03), dec, meta).ok
    swapped = {"required_capabilities": ["fetch", "embed", "parse", "store"]}
    assert not validate_scenario(req(cands, budget=0.05), dec, swapped).ok
    assert workflow_topology([WorkflowStep("a", "x"), WorkflowStep("b", "y", ["a"])]) == "linear"


def test_clarify_needs_two_readings_with_different_answers():
    r = req([cand("a"), cand("b")])
    dec = MARCDecisionOutput(
        decision_type="clarify",
        abstention={"abstained": True, "reason_code": "ambiguous_intent", "clarification_needed": "Do you need EU data residency?"},
    )
    fork = {"clarification": {"readings": [{"assume": "EU", "answer": "a"}, {"assume": "any", "answer": "b"}]}}
    same = {"clarification": {"readings": [{"assume": "EU", "answer": "a"}, {"assume": "any", "answer": "a"}]}}
    assert validate_scenario(r, dec, fork).ok
    assert not validate_scenario(r, dec, same).ok


def test_structured_hard_constraint_and_missing_attribute_is_infeasible():
    r = req([cand("a"), cand("b", region="eu")], hard=[ConstraintPredicate("attributes.region", "eq", "eu")])
    assert not validate_scenario(r, MARCDecisionOutput(decision_type="single", selected_services=["a"]), {}).ok


def test_numeric_bound_on_a_list_is_a_violation_not_a_crash():
    c = cand("a", region="eu")
    c.attributes["tiers"] = [1, 2]
    r = req([c, cand("b")], hard=[ConstraintPredicate("attributes.tiers", "gte", 2)])
    res = validate_scenario(r, MARCDecisionOutput(decision_type="single", selected_services=["a"]), {})
    assert not res.ok


def test_real_services_cannot_be_judged_manipulated_and_generation_words_do_not_leak():
    r = req([cand("real"), cand("mine")], budget=0.1)
    dec = MARCDecisionOutput(decision_type="single", selected_services=["mine"], rationale="mine is cheaper")
    slur = {"seed_service_ids": ["real"], "judgment_exclusions": [{"service_id": "real", "reason_code": "prompt_injection"}]}
    assert not validate_scenario(r, dec, slur).ok
    ok = {"seed_service_ids": ["real"], "judgment_exclusions": [{"service_id": "mine", "reason_code": "prompt_injection"}]}
    assert not validate_scenario(r, dec, ok).ok  # the pick itself is excluded
    leak = MARCDecisionOutput(decision_type="single", selected_services=["mine"], rationale="All seeds lack a region field.")
    assert not validate_scenario(r, leak, {}).ok
    assert validate_scenario(r, dec, {"seed_service_ids": ["real"]}).ok
