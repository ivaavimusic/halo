"""One command that scores a model on MARC-eval-unseen and on a general-knowledge regression check.

    python -m marc.eval_model --model Qwen/Qwen3.5-0.8B --output /tmp/marc-eval/base.json --schema-hint
    python -m marc.eval_model --model singularity-layer/Singularity-MARC-0.8B --output /tmp/marc-eval/marc.json --schema-hint

``--backend hf`` (default) runs in the Halo training image through Halo's own loader; ``--backend vllm`` runs in
Halo's vLLM image (``halo:vllm-0.32.0-1.3.0``) and is much faster. No install, no token. Decisions are greedy, so the
seed only picks the permutation subset, its candidate orders and the MMLU sample.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoTokenizer

from marc.model_scoring import permutation_consistency, permuted_row, score, with_schema_hint
from marc.typed_decisions import answers_from_generation, score_typed

logger = logging.getLogger(__name__)

EVAL_DATASET = "singularity-layer/MARC-eval-unseen"
LETTERS = "ABCDEFGHIJ"


def _choice_prompt(question: str, choices: list[str]) -> str:
    body = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"Question: {question}\n{body}\nAnswer:"


class HFBackend:
    """transformers generation on a model loaded through Halo's loader (text tower only)."""

    def __init__(self, name: str, batch_size: int) -> None:
        import torch  # noqa: PLC0415 - the vLLM image runs without Halo's torch stack

        from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
        from halo.model_loading.model_preparation import auto_load_model  # noqa: PLC0415

        self.torch = torch
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = auto_load_model(name, text_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        finalize_loaded_model(model)
        self.model = model.cuda().eval()

    def generate(self, prompts: dict[str, str], max_new_tokens: int) -> dict[str, str]:
        tok = self.tokenizer
        order = sorted(prompts, key=lambda rid: -len(tok(prompts[rid])["input_ids"]))
        stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
        outputs: dict[str, str] = {}
        with self.torch.inference_mode():
            for i in range(0, len(order), self.batch_size):
                ids = order[i : i + self.batch_size]
                enc = tok([prompts[r] for r in ids], return_tensors="pt", padding=True, add_special_tokens=False)
                enc = enc.to("cuda")
                out = self.model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                )
                for rid, seq in zip(ids, out[:, enc["input_ids"].shape[1] :], strict=True):
                    outputs[rid] = tok.decode(seq, skip_special_tokens=True)
                logger.info("generated %d/%d", min(i + self.batch_size, len(order)), len(order))
        return outputs

    def choice_accuracy(self, items: list[tuple[str, list[str], int]]) -> float:
        tok = self.tokenizer
        letter_ids = [tok(f" {c}", add_special_tokens=False)["input_ids"][-1] for c in LETTERS]
        right = 0
        with self.torch.inference_mode():
            for i in range(0, len(items), self.batch_size):
                batch = items[i : i + self.batch_size]
                enc = tok([_choice_prompt(q, c) for q, c, _ in batch], return_tensors="pt", padding=True).to("cuda")
                logits = self.model(**enc).logits[:, -1, :]
                for row, (_, choices, answer) in zip(logits, batch, strict=True):
                    right += int(int(self.torch.argmax(row[letter_ids[: len(choices)]])) == answer)
        return round(right / len(items), 4)


class VLLMBackend:
    """vLLM offline generation, greedy; the letter check reads the first token's top log-probs."""

    def __init__(self, name: str) -> None:
        from vllm import LLM, SamplingParams  # noqa: PLC0415 - present only in the vLLM image

        self.sampling = SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.llm = LLM(model=name, dtype="bfloat16", max_model_len=12288, seed=0, enable_prefix_caching=True)

    def generate(self, prompts: dict[str, str], max_new_tokens: int) -> dict[str, str]:
        ids = list(prompts)
        params = self.sampling(temperature=0.0, max_tokens=max_new_tokens, stop=["<|im_end|>"])
        outs = self.llm.generate([prompts[r] for r in ids], params)
        return {rid: o.outputs[0].text for rid, o in zip(ids, outs, strict=True)}

    def choice_accuracy(self, items: list[tuple[str, list[str], int]]) -> float:
        letter_ids = [self.tokenizer(f" {c}", add_special_tokens=False)["input_ids"][-1] for c in LETTERS]
        params = self.sampling(temperature=0.0, max_tokens=1, logprobs=20)
        outs = self.llm.generate([_choice_prompt(q, c) for q, c, _ in items], params)
        right = 0
        for o, (_, choices, answer) in zip(outs, items, strict=True):
            top = o.outputs[0].logprobs[0]
            scores = [top[t].logprob if t in top else -math.inf for t in letter_ids[: len(choices)]]
            right += int(scores.index(max(scores)) == answer)
        return round(right / len(items), 4)


def load_split(repo: str, split: str, subset: str = "") -> list[dict]:
    """Rows of a public Hub dataset split from its JSONL or parquet files, through huggingface_hub alone: Halo's vLLM
    image has no ``datasets``, and the judges' rerun installs nothing."""
    files = [
        f
        for f in list_repo_files(repo, repo_type="dataset")
        if f.endswith((".jsonl", ".parquet")) and (not subset or f.startswith(f"{subset}/")) and split in Path(f).name
    ]
    if not files:
        raise FileNotFoundError(f"no {split} files for {repo} {subset}")
    rows: list[dict] = []
    for f in sorted(files):
        path = hf_hub_download(repo, f, repo_type="dataset")
        if f.endswith(".jsonl"):
            rows += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            import pyarrow.parquet as pq  # noqa: PLC0415 - only the general check reads parquet

            rows += pq.read_table(path).to_pylist()
    return rows


def general_items(seed: int, mmlu_rows: int) -> dict[str, list[tuple[str, list[str], int]]]:
    arc = load_split("allenai/ai2_arc", "test", "ARC-Challenge")
    arc_items = [(r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])) for r in arc]
    mmlu = load_split("cais/mmlu", "test", "all")
    mmlu = random.Random(seed).sample(mmlu, mmlu_rows)
    return {"arc_challenge": arc_items, "mmlu_sample": [(r["question"], r["choices"], r["answer"]) for r in mmlu]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on MARC-eval-unseen plus a general regression check.")
    parser.add_argument("--model", required=True, help="Hub id or local path")
    parser.add_argument("--output", required=True, help="JSON report path (keep it outside the repository)")
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N eval rows (smoke runs)")
    parser.add_argument("--perm-rows", type=int, default=300, help="rows re-asked with candidates reordered")
    parser.add_argument("--mmlu-rows", type=int, default=1000)
    parser.add_argument("--schema-hint", action="store_true", help="append the output schema to the system prompt")
    parser.add_argument("--batch-size", type=int, default=32, help="hf backend only")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    started = time.time()
    rng = random.Random(args.seed)
    rows = load_split(EVAL_DATASET, "test")
    if args.limit:
        rows = rows[: args.limit]
    if args.schema_hint:
        rows = [{**r, "messages": with_schema_hint(r["messages"])} for r in rows]
    backend = HFBackend(args.model, args.batch_size) if args.backend == "hf" else VLLMBackend(args.model)

    def prompts(rs: list[dict]) -> dict[str, str]:
        tok = backend.tokenizer
        return {
            r["id"]: tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in rs
        }

    t0 = time.time()
    outputs = backend.generate(prompts(rows), args.max_new_tokens)
    seconds_per_row = (time.time() - t0) / len(rows)
    report = {
        "model": args.model,
        "backend": args.backend,
        "seed": args.seed,
        "schema_hint": args.schema_hint,
        "marc": score(rows, outputs),
        "typed": score_typed(rows, {rid: answers_from_generation(t) for rid, t in outputs.items()}),
        "batched_seconds_per_row": round(seconds_per_row, 4),
    }

    perm_rows = rng.sample(rows, min(args.perm_rows, len(rows)))
    permuted = [permuted_row(r, rng) for r in perm_rows]
    report["permutation"] = permutation_consistency(
        perm_rows, outputs, backend.generate(prompts(permuted), args.max_new_tokens)
    )

    report["general"] = {
        name: backend.choice_accuracy(items) for name, items in general_items(args.seed, args.mmlu_rows).items()
    }
    report["minutes"] = round((time.time() - started) / 60, 1)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    out.with_suffix(".outputs.jsonl").write_text(
        "".join(json.dumps({"id": r, "text": t}) + "\n" for r, t in outputs.items())
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
