"""One command that scores a model on MARC-eval-unseen and on a general-knowledge regression check.

    python -m marc.eval_model --model Qwen/Qwen3.5-0.8B --output /tmp/marc-eval/base.json
    python -m marc.eval_model --model singularity-layer/Singularity-MARC-0.8B --output /tmp/marc-eval/marc.json

Runs in the Halo image (torch, transformers, datasets; no install, no token). MARC decisions are greedy, so the
seed only picks the permutation subset, its candidate orders and the MMLU sample.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model
from marc.model_scoring import permutation_consistency, permuted_row, score, with_schema_hint
from marc.typed_decisions import answers_from_generation, score_typed

logger = logging.getLogger(__name__)

EVAL_DATASET = "singularity-layer/MARC-eval-unseen"
LETTERS = "ABCDEFGHIJ"


def load_model(name: str):
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = auto_load_model(name, text_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    finalize_loaded_model(model)
    return tokenizer, model.cuda().eval()


@torch.inference_mode()
def generate(tokenizer, model, rows: list[dict], batch_size: int, max_new_tokens: int) -> dict[str, str]:
    prompts = {
        r["id"]: tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
        for r in rows
    }
    lengths = {rid: len(tokenizer(p)["input_ids"]) for rid, p in prompts.items()}
    order = sorted(prompts, key=lambda rid: -lengths[rid])
    stop = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    outputs: dict[str, str] = {}
    for i in range(0, len(order), batch_size):
        ids = order[i : i + batch_size]
        enc = tokenizer([prompts[rid] for rid in ids], return_tensors="pt", padding=True, add_special_tokens=False).to(
            "cuda"
        )
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=stop,
            pad_token_id=tokenizer.pad_token_id,
        )
        for rid, seq in zip(ids, out[:, enc["input_ids"].shape[1] :], strict=True):
            outputs[rid] = tokenizer.decode(seq, skip_special_tokens=True)
        logger.info("generated %d/%d", min(i + batch_size, len(order)), len(order))
    return outputs


def _choice_prompt(question: str, choices: list[str]) -> str:
    body = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"Question: {question}\n{body}\nAnswer:"


@torch.inference_mode()
def multiple_choice_accuracy(tokenizer, model, items: list[tuple[str, list[str], int]], batch_size: int) -> float:
    """Accuracy of the highest next-token logit among the answer letters, on a plain (non-chat) prompt."""
    letter_ids = [tokenizer(f" {LETTERS[i]}", add_special_tokens=False)["input_ids"][-1] for i in range(len(LETTERS))]
    right = 0
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        enc = tokenizer([_choice_prompt(q, c) for q, c, _ in batch], return_tensors="pt", padding=True).to("cuda")
        logits = model(**enc).logits[:, -1, :]
        for row, (_, choices, answer) in zip(logits, batch, strict=True):
            right += int(int(torch.argmax(row[letter_ids[: len(choices)]])) == answer)
    return round(right / len(items), 4)


def general_items(seed: int, mmlu_rows: int) -> dict[str, list[tuple[str, list[str], int]]]:
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = [(r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])) for r in arc]
    mmlu = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=seed).select(range(mmlu_rows))
    return {"arc_challenge": arc_items, "mmlu_sample": [(r["question"], r["choices"], r["answer"]) for r in mmlu]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on MARC-eval-unseen plus a general regression check.")
    parser.add_argument("--model", required=True, help="Hub id or local path")
    parser.add_argument("--output", required=True, help="JSON report path (keep it outside the repository)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N eval rows (smoke runs)")
    parser.add_argument("--perm-rows", type=int, default=300, help="rows re-asked with candidates reordered")
    parser.add_argument("--mmlu-rows", type=int, default=1000)
    parser.add_argument("--schema-hint", action="store_true", help="append the output schema to the system prompt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    started = time.time()
    rng = random.Random(args.seed)
    rows = list(load_dataset(EVAL_DATASET, split="test"))
    if args.limit:
        rows = rows[: args.limit]
    if args.schema_hint:
        rows = [{**r, "messages": with_schema_hint(r["messages"])} for r in rows]
    tokenizer, model = load_model(args.model)

    outputs = generate(tokenizer, model, rows, args.batch_size, args.max_new_tokens)
    report = {
        "model": args.model,
        "seed": args.seed,
        "schema_hint": args.schema_hint,
        "marc": score(rows, outputs),
        "typed": score_typed(rows, {rid: answers_from_generation(t) for rid, t in outputs.items()}),
    }

    perm_rows = rng.sample(rows, min(args.perm_rows, len(rows)))
    permuted = [permuted_row(r, rng) for r in perm_rows]
    perm_outputs = generate(tokenizer, model, permuted, args.batch_size, args.max_new_tokens)
    report["permutation"] = permutation_consistency(perm_rows, outputs, perm_outputs)

    report["general"] = {
        name: multiple_choice_accuracy(tokenizer, model, items, args.batch_size)
        for name, items in general_items(args.seed, args.mmlu_rows).items()
    }
    report["minutes"] = round((time.time() - started) / 60, 1)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    out.with_suffix(".outputs.jsonl").write_text(
        "".join(json.dumps({"id": rid, "text": text}) + "\n" for rid, text in outputs.items())
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
