"""CPU unit tests for MARC dataset synthesis, counterfactuals, and train/eval leakage checks."""

import json
from pathlib import Path

import pytest

from marc.catalog_builder import curated_foundation_catalog
from marc.dataset_synth import build_datasets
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
