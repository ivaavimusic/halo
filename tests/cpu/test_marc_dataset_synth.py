"""CPU unit tests for MARC dataset synthesis, counterfactuals, and train/eval leakage checks."""

import json
from pathlib import Path

import pytest

from marc.catalog_builder import curated_foundation_catalog
from marc.dataset_synth import build_datasets, shortcut_audit
from marc.schema import DecisionRequest, MARCDecisionOutput, ServiceCandidate, WorkflowStep, verify_decision_output

pytestmark = pytest.mark.cpu


def test_build_datasets_zero_leakage_and_valid_decisions(tmp_path: Path):
    cat_path = tmp_path / "catalog.jsonl"
    with cat_path.open("w", encoding="utf-8") as fh:
        for c in curated_foundation_catalog():
            fh.write(json.dumps(c.to_dict()) + "\n")

    out_dir = tmp_path / "out"
    stats = build_datasets(cat_path, out_dir, seed=7, train_scale=1)
    assert stats["train_examples"] > 500
    assert stats["eval_unseen_examples"] > 100

    train_providers = set()
    eval_providers = set()
    for split_name, bucket in (("train.jsonl", train_providers), ("eval_unseen.jsonl", eval_providers)):
        with (out_dir / split_name).open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                req_d = row["request"]
                req = DecisionRequest(
                    request_id=req_d["request_id"],
                    intent=req_d["intent"],
                    candidates=[ServiceCandidate(**c) for c in req_d["candidates"]],
                    natural_language_constraints=req_d["natural_language_constraints"],
                    max_total_budget_usd=req_d["max_total_budget_usd"],
                )
                dec_d = row["expected_decision"]
                dec = MARCDecisionOutput(
                    decision_type=dec_d["decision_type"],
                    selected_services=dec_d["selected_services"],
                    rejected_services=dec_d["rejected_services"],
                    workflow_steps=[WorkflowStep(**s) for s in dec_d["workflow_steps"]],
                    confidence=dec_d["confidence"],
                    abstention=dec_d["abstention"],
                )
                ok, violations = verify_decision_output(req, dec)
                assert ok, violations
                for c in req.candidates:
                    if not c.service_id.startswith("synth_"):
                        bucket.add(c.provider)

    assert train_providers.isdisjoint(eval_providers)


def test_missing_reviews_not_treated_as_negative():
    from marc.catalog_builder import _normalize_candidate_signals
    from marc.dataset_synth import _soft_utility

    unreviewed = _normalize_candidate_signals(
        ServiceCandidate(
            service_id="small_new",
            name="Small New Tool",
            provider="small_co",
            protocol="rest",
            endpoint_or_command="https://small.example",
            description="New tool with no reviews yet",
            pricing={"unit_cost_usd": 0.01},
            trust={"ratings": [{"source": "github", "score": 3.0, "count": 5}]},
        )
    )
    # Give it explicitly empty reputation signals vs verified bad rating
    unreviewed.trust["reputation_signals"] = []
    unreviewed.trust["ratings"] = []
    unreviewed.trust["review_status"] = "missing_not_negative"

    flawed = _normalize_candidate_signals(
        ServiceCandidate(
            service_id="big_flawed",
            name="Big Flawed Tool",
            provider="big_co",
            protocol="rest",
            endpoint_or_command="https://big.example",
            description="Popular tool with poor verified rating",
            pricing={"unit_cost_usd": 0.01},
            trust={"ratings": [{"source": "producthunt_g2_reviews", "score": 2.0, "count": 200, "verified": True}]},
        )
    )
    assert _soft_utility(unreviewed, []) > _soft_utility(flawed, [])


def test_nl_only_targets_are_not_the_cheapest_by_construction(tmp_path: Path):
    # The NL-only privacy rows used to give the local_only target a $0 price, so "pick the
    # cheapest" scored 100% without reading the constraint. The target may still be cheapest by
    # chance, so the rate must stay near 1 / number of candidates.
    cat_path = tmp_path / "catalog.jsonl"
    with cat_path.open("w", encoding="utf-8") as fh:
        for c in curated_foundation_catalog():
            fh.write(json.dumps(c.to_dict()) + "\n")
    build_datasets(cat_path, tmp_path / "out", seed=7, train_scale=1)
    rows = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").open(encoding="utf-8")]
    audit = shortcut_audit(rows)
    for family in ("nl_only_constraints", "synthetic_protocol_tradeoff", "nl_only_privacy", "missing_vs_negative_evidence"):
        if family not in audit or audit[family]["n"] < 20:
            continue
        assert audit[family]["cheapest"] <= audit[family]["chance"] + 0.15, (family, audit[family])
    cf_rows = [r for r in rows if r["family"].startswith("real_counterfactual")]
    assert cf_rows and all(r["cf_group"].startswith("train_cf_") for r in cf_rows)
