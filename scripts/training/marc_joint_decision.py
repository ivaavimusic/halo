#!/usr/bin/env python3
"""Train and evaluate MARC Stage 2 (System-1 Joint Decision Head) inside Halo.

Supports both controlled experimental arms on the unmodified Halo 1.3.0 image:
  1. Direct baseline: Stage 2 Joint Head on unmodified Qwen/Qwen3.5-0.8B
  2. Full MARC:       Stage 2 Joint Head on Stage-1 Halo (SFT + WhiteCircle GRPO) checkpoint
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model
from marc.joint_decision import MARCJointHead, MARCJointHeadConfig, compute_joint_loss
from marc.schema import DecisionRequest, MARCDecisionOutput, ServiceCandidate, WorkflowStep, verify_decision_output


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def _format_context(req: dict[str, Any]) -> str:
    payload = {
        "intent": req["intent"],
        "natural_language_constraints": req.get("natural_language_constraints", ""),
        "structured_constraints": req.get("structured_constraints", []),
        "max_total_budget_usd": req.get("max_total_budget_usd"),
    }
    return "CONTEXT:\n" + json.dumps(payload, ensure_ascii=False)


def _format_candidate(cand: dict[str, Any]) -> str:
    return "CANDIDATE:\n" + json.dumps(cand, ensure_ascii=False)


@torch.no_grad()
def _encode_texts(
    backbone: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    out = backbone(**enc, output_hidden_states=True, use_cache=False)
    last_hidden = out.hidden_states[-1].float()
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return pooled


def _build_targets(row: dict[str, Any]) -> tuple[int, list[float], list[list[float]]]:
    cands = row["request"]["candidates"]
    k = len(cands)
    id_to_idx = {c["service_id"]: i for i, c in enumerate(cands)}
    dec = row["expected_decision"]
    selected = dec.get("selected_services", [])

    if dec["decision_type"] in ("abstain", "clarify") or not selected:
        choice_idx = k  # [ABSTAIN] slot
    else:
        choice_idx = id_to_idx.get(selected[0], k)

    member_mask = [1.0 if c["service_id"] in selected else 0.0 for c in cands]
    edge_adj = [[0.0 for _ in range(k)] for _ in range(k)]
    step_to_svc = {s["step_id"]: s["service_id"] for s in dec.get("workflow_steps", [])}
    for s in dec.get("workflow_steps", []):
        dst = id_to_idx.get(s["service_id"])
        if dst is None:
            continue
        for dep in s.get("depends_on", []):
            src_sid = step_to_svc.get(dep)
            if src_sid in id_to_idx:
                edge_adj[id_to_idx[src_sid]][dst] = 1.0
    return choice_idx, member_mask, edge_adj


def _decode_prediction(row: dict[str, Any], out: dict[str, torch.Tensor]) -> MARCDecisionOutput:
    cands = row["request"]["candidates"]
    k = len(cands)
    probs = out["calibrated_probs"][0].detach().cpu()
    best_idx = int(probs.argmax().item())
    conf = round(float(probs[best_idx].item()), 4)

    if best_idx == k:
        return MARCDecisionOutput(
            decision_type="abstain",
            selected_services=[],
            confidence=conf,
            abstention={"abstained": True, "reason_code": "system1_abstain", "unmet_constraints": []},
        )

    member_probs = torch.sigmoid(out["member_logits"][0]).detach().cpu()
    selected_indices = [i for i in range(k) if member_probs[i].item() >= 0.5]
    if len(selected_indices) > 1:
        edge_probs = torch.sigmoid(out["edge_logits"][0]).detach().cpu()
        steps = []
        for pos, idx in enumerate(selected_indices):
            deps = [
                f"step_{src}"
                for src in selected_indices
                if src != idx and edge_probs[src, idx].item() >= 0.5 and src < idx
            ]
            steps.append(
                WorkflowStep(
                    step_id=f"step_{idx}",
                    service_id=cands[idx]["service_id"],
                    depends_on=deps,
                    estimated_cost_usd=float(cands[idx].get("pricing", {}).get("unit_cost_usd") or 0.0),
                )
            )
        return MARCDecisionOutput(
            decision_type="workflow",
            selected_services=[cands[i]["service_id"] for i in selected_indices],
            workflow_steps=steps,
            confidence=conf,
        )

    return MARCDecisionOutput(
        decision_type="single",
        selected_services=[cands[best_idx]["service_id"]],
        confidence=conf,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MARC Stage-2 System-1 Joint Decision Head.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--train-file", default="data/marc/train.jsonl")
    parser.add_argument("--eval-file", default="data/marc/eval_unseen.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/marc-joint-head")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # Qwen3.5 ships as a multimodal checkpoint: Halo's loader builds its text tower only.
    backbone = auto_load_model(args.model, text_only=True, dtype=dtype)
    finalize_loaded_model(backbone)
    backbone = backbone.to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    hidden_size = getattr(getattr(backbone.config, "text_config", backbone.config), "hidden_size", 1024)
    head = MARCJointHead(MARCJointHeadConfig(backbone_hidden_size=hidden_size)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)

    train_rows = _load_jsonl(Path(args.train_file))
    val_cut = max(20, int(0.1 * len(train_rows)))
    val_rows, fit_rows = train_rows[:val_cut], train_rows[val_cut:]

    # Pre-encode frozen backbone representations once for fast joint-head optimization
    def encode_dataset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        encoded_items = []
        for row in rows:
            cands = row["request"]["candidates"]
            if not cands:
                continue
            texts = [_format_context(row["request"])] + [_format_candidate(c) for c in cands]
            vecs = _encode_texts(backbone, tokenizer, texts, args.max_length, device).cpu()
            choice_idx, member_mask, edge_adj = _build_targets(row)
            encoded_items.append(
                {
                    "row": row,
                    "ctx": vecs[0:1],
                    "cands": vecs[1:].unsqueeze(0),
                    "mask": torch.ones((1, len(cands)), dtype=torch.bool),
                    "choice_idx": torch.tensor([choice_idx], dtype=torch.long),
                    "member_mask": torch.tensor([member_mask], dtype=torch.float32),
                    "edge_adj": torch.tensor([edge_adj], dtype=torch.float32),
                }
            )
        return encoded_items

    fit_cache = encode_dataset(fit_rows)
    val_cache = encode_dataset(val_rows)

    for epoch in range(args.epochs):
        head.train()
        random.shuffle(fit_cache)
        total_loss = 0.0
        for item in fit_cache:
            optimizer.zero_grad()
            out = head(item["ctx"].to(device), item["cands"].to(device), item["mask"].to(device))
            losses = compute_joint_loss(
                out,
                item["choice_idx"].to(device),
                item["member_mask"].to(device),
                item["edge_adj"].to(device),
                item["mask"].to(device),
            )
            losses["loss"].backward()
            optimizer.step()
            total_loss += float(losses["loss"].item())
        print(f"epoch={epoch + 1} train_loss={total_loss / max(1, len(fit_cache)):.4f}")

    # Validation temperature calibration (fit ONLY log_temperature on val split)
    head.eval()
    temp_opt = torch.optim.LBFGS([head.log_temperature], lr=0.05, max_iter=30)
    with torch.no_grad():
        val_logits = [head(v["ctx"].to(device), v["cands"].to(device), v["mask"].to(device))["choice_logits"] for v in val_cache]
        val_targets = [v["choice_idx"].to(device) for v in val_cache]

    def _temp_closure() -> torch.Tensor:
        temp_opt.zero_grad()
        temp = torch.clamp(head.log_temperature.exp(), min=0.05, max=10.0)
        nll = sum(F.cross_entropy(lg / temp, tg) for lg, tg in zip(val_logits, val_targets)) / max(1, len(val_logits))
        nll.backward()
        return nll

    if val_logits:
        temp_opt.step(_temp_closure)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), out_dir / "marc_joint_head.pt")

    # Evaluate on strictly held-out unseen eval split + check deterministic verification & permutation drift
    eval_rows = _load_jsonl(Path(args.eval_file))
    preds_out: list[dict[str, Any]] = []
    max_perm_drift = 0.0
    for item in encode_dataset(eval_rows):
        with torch.no_grad():
            out = head(item["ctx"].to(device), item["cands"].to(device), item["mask"].to(device))
            k = item["cands"].shape[1]
            if k > 1:
                perm = torch.randperm(k)
                out_perm = head(item["ctx"].to(device), item["cands"][:, perm, :].to(device), item["mask"][:, perm].to(device))
                inv = torch.argsort(perm)
                reordered = torch.cat([out_perm["calibrated_probs"][:, inv], out_perm["calibrated_probs"][:, k:]], dim=-1)
                drift = (out["calibrated_probs"] - reordered).abs().max().item()
                max_perm_drift = max(max_perm_drift, drift)
        pred = _decode_prediction(item["row"], out)
        preds_out.append({"id": item["row"]["id"], "prediction": pred.to_dict()})

    with (out_dir / "eval_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in preds_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"saved": str(out_dir), "eval_count": len(preds_out), "max_permutation_drift": max_perm_drift}, indent=2))


if __name__ == "__main__":
    main()
