"""CPU tests for scenario assembly: opaque ids, untouched seeds, and the grader agreement rule."""

import random

import pytest

from marc.scenario_gen import (
    ABSTAIN_BLOCKERS,
    PAYMENT_RE,
    CLARIFY_FACTS,
    Spec,
    assemble,
    evidence_richness_error,
    grader_agrees,
    normalize_protocol,
    payment_theme_error,
    plan_specs,
    price_role_error,
    split_pools,
)
from marc.schema import DecisionRequest, MARCDecisionOutput, ServiceCandidate, WorkflowStep

pytestmark = pytest.mark.cpu


def seed(sid, price):
    return {
        "service_id": sid, "name": sid, "provider": sid, "protocol": "rest", "endpoint_or_command": "u",
        "description": "d", "capabilities": ["x"], "pricing": {"unit_cost_usd": price}, "attributes": {},
    }


def test_assemble_remaps_ids_everywhere_and_keeps_seed_evidence():
    spec = Spec(0, "train", "tradeoff_single", "single", "u", None, "hard", 1,
                [seed("zapier_abc", 0.02), seed("x402_baz_def", 0.01)], ("baseten", "m"), ("nebius", "g"))
    authored = {
        "intent": "pick", "natural_language_constraints": "",
        "structured_constraints": [{"key": "pricing.unit_cost_usd", "op": "lte", "value": 0.05, "enforcement": "hard"}],
        "max_total_budget_usd": 0.05,
        "new_candidates": [seed("new_1", 0.03) | {"pricing": {"unit_cost_usd": 0.03}}],
        "decision": {"decision_type": "single", "selected_services": ["zapier_abc"], "rationale": "zapier_abc beats new_1",
                     "rejected_services": [{"service_id": "new_1", "reason": "new_1 costs more"}]},
        "label_meta": {"judgment_exclusions": [{"service_id": "x402_baz_def", "reason_code": "prompt_injection"}]},
    }
    req, dec, meta, problems, mapping = assemble(spec, authored, random.Random(1))
    assert set(mapping) == {"zapier_abc", "x402_baz_def", "new_1"}
    ids = [c.service_id for c in req.candidates]
    assert not problems and all(i.startswith("svc_") for i in ids) and len(set(ids)) == 3
    picked = next(c for c in req.candidates if c.service_id == dec.selected_services[0])
    assert picked.name == "zapier_abc" and picked.pricing["unit_cost_usd"] == 0.02
    assert "zapier_abc" not in dec.rationale and "new_1" not in dec.rejected_services[0]["reason"]
    assert meta["judgment_exclusions"][0]["service_id"] in ids


def test_grader_must_match_services_and_dag_edges():
    gold = MARCDecisionOutput(
        decision_type="workflow", selected_services=["a", "b", "c"],
        workflow_steps=[WorkflowStep("s1", "a"), WorkflowStep("s2", "b", ["s1"]), WorkflowStep("s3", "c", ["s1"])],
    )
    same = {"decision_type": "workflow", "workflow_steps": [
        {"step_id": "x", "service_id": "a", "depends_on": []},
        {"step_id": "y", "service_id": "b", "depends_on": ["x"]},
        {"step_id": "z", "service_id": "c", "depends_on": ["x"]}]}
    chain = {"decision_type": "workflow", "workflow_steps": [
        {"step_id": "x", "service_id": "a", "depends_on": []},
        {"step_id": "y", "service_id": "b", "depends_on": ["x"]},
        {"step_id": "z", "service_id": "c", "depends_on": ["y"]}]}
    assert grader_agrees(gold, same)[0]
    assert not grader_agrees(gold, chain)[0]
    assert not grader_agrees(gold, {"decision_type": "abstain"})[0]


def test_split_pools_never_puts_one_brand_in_both_splits():
    cat = [seed(f"s{i}", 0.01) | {"name": f"Brand{i % 40}", "provider": f"prov{i % 40}"} for i in range(400)]
    pools = split_pools(cat, eval_fraction=0.3)
    train = {r["name"] for r in pools["train"]}
    ev = {r["name"] for r in pools["eval_unseen"]}
    assert train and ev and not train & ev


def test_protocol_spellings_are_normalised():
    assert {normalize_protocol(p) for p in ("REST", "rest_api", "Rest", "https")} == {"rest"}
    assert normalize_protocol("x402 pay-per-request") == "x402"
    assert normalize_protocol("GraphQL") == "graphql"


def test_price_role_is_enforced_for_single_picks():
    cands = [ServiceCandidate(service_id=i, name=i, provider=i, protocol="rest", endpoint_or_command="u",
                              description="d", pricing={"unit_cost_usd": c}) for i, c in (("a", 0.01), ("b", 0.05))]
    req = DecisionRequest(request_id="r", intent="x", candidates=cands)
    cheap = MARCDecisionOutput(decision_type="single", selected_services=["a"])
    pricey = MARCDecisionOutput(decision_type="single", selected_services=["b"])
    assert price_role_error(req, cheap, True) == "" and price_role_error(req, pricey, False) == ""
    assert price_role_error(req, cheap, False) and price_role_error(req, pricey, True)
    assert price_role_error(req, cheap, None) == ""


def test_clarify_and_abstain_specs_get_a_theme_and_singles_do_not():
    cat = [seed(f"s{i}", 0.01) | {"name": f"B{i}", "provider": f"p{i}", "categories": ["C" if i % 2 else "D"]} for i in range(60)]
    pools = {"train": cat, "eval_unseen": cat}
    specs = plan_specs(pools, 12, "train", 3, types=["underspecified_clarify"] * 4 + ["infeasible_abstain"] * 4 + ["tradeoff_single"] * 4)
    assert all(s.theme in CLARIFY_FACTS for s in specs if s.target == "clarify")
    assert all(s.theme in ABSTAIN_BLOCKERS for s in specs if s.target == "abstain")
    assert all(s.theme is None and s.pick_cheapest is not None for s in specs if s.target == "single")


def test_payment_wording_only_in_payment_themed_specs():
    cands = [ServiceCandidate(service_id="a", name="a", provider="a", protocol="rest", endpoint_or_command="u", description="d")]
    req = DecisionRequest(request_id="r", intent="Store logs", candidates=cands, natural_language_constraints="No credit card.")
    plain = Spec(0, "train", "infeasible_abstain", "abstain", "latency-critical", None, "hard", 1, [], ("a", "b"), ("c", "d"),
                 theme="a latency SLA no candidate meets")
    pay = Spec(0, "train", "infeasible_abstain", "abstain", "latency-critical", None, "hard", 1, [], ("a", "b"), ("c", "d"),
               theme="a payment method (no card / crypto only) no candidate accepts")
    assert payment_theme_error(req, plain)
    assert payment_theme_error(req, pay) == ""


def test_payment_rule_regex_ignores_crypto_task_domains():
    assert PAYMENT_RE.search("The agent can only pay per request in USDC")
    assert PAYMENT_RE.search("No credit card on file.")
    assert PAYMENT_RE.search("Payments must be in USDC")
    assert not PAYMENT_RE.search("Monitor a crypto wallet's balance and alert on drops")
    assert not PAYMENT_RE.search("Fetch the USDC price from a DEX")


def test_evidence_richness_requires_dated_reviews_status_pros_cons_and_a_missing_review():
    def c(sid, reviews, status=None, pros=None, cons=None):
        ev = {"reviews": reviews}
        if status:
            ev["status_page"] = {"indicator": status}
        if pros:
            ev["pros"], ev["cons"] = pros, cons
        return ServiceCandidate(service_id=sid, name=sid, provider=sid, protocol="rest", endpoint_or_command="u",
                                description="d", real_world_profile={"evidence": ev})
    rv = lambda s: {"platform": "g2", "score": s, "scale_max": 5, "count": 40, "observed_at": "2026-11-01"}  # noqa: E731
    spec = Spec(0, "train", "tradeoff_single", "single", "u", None, "hard", 1, [], ("a", "b"), ("c", "d"),
                evidence_focus=True, conflict=True)
    good = DecisionRequest(request_id="r", intent="x", candidates=[
        c("a", [rv(4.6), rv(2.4)], status="none", pros=["fast"], cons=["pricey"]), c("b", [rv(4.0)]), c("c", [])])
    assert evidence_richness_error(good, spec) == ""
    thin = DecisionRequest(request_id="r", intent="x", candidates=[c("a", [rv(4.6)]), c("b", [rv(4.0)])])
    err = evidence_richness_error(thin, spec)
    assert "status_page" in err and "pros" in err and "no reviews" in err and "conflict" in err
