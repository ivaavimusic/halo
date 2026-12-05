"""Local (Mac, torch MPS) helpers for the MARC steering experiment. No network, no paid calls.

- load(): the model in bf16 on MPS (falls back to CPU).
- prompt(): the exact judges' prompt (chat template on system+user, schema hint appended, generation prompt).
- mode_probs(): one forward pass with the decision prefix '{"decision_type": "' teacher-forced; returns the
  probability of each mode's first token and optionally the residual / down_proj inputs at that position.
- generate(): greedy batched generation (same settings as marc.eval_model's HF backend).
- Hooks: add_hook() adds alpha * r to the output of layer L (activation steering, for screening);
  fold_conditional() writes the rank-1 conditional edit into mlp.down_proj of layer L (shippable weights).
"""
from __future__ import annotations

import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from marc.model_scoring import with_schema_hint

PREFIX = '{"decision_type": "'
MODES = ["single", "abstain", "workflow", "clarify"]


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(path: str):
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device()).eval()
    return tok, model


def prompt(tok, row: dict) -> str:
    msgs = with_schema_hint(row["messages"])[:2]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def mode_token_ids(tok) -> dict[str, int]:
    base = len(tok.encode(PREFIX))
    return {m: tok.encode(PREFIX + m)[base] for m in MODES}


def layers(model):
    return model.model.layers


@torch.inference_mode()
def mode_probs(tok, model, texts: list[str], capture_layers: tuple[int, ...] = (), batch: int = 1):
    """texts = full prompts; returns list of {mode: p} and, per captured layer, residual-out and down_proj-in at the
    decision position (float32 CPU tensors [n, d])."""
    ids = mode_token_ids(tok)
    res = {L: [] for L in capture_layers}
    mlp_in = {L: [] for L in capture_layers}
    hooks = []
    cur = {}
    for L in capture_layers:
        lay = layers(model)[L]
        hooks.append(lay.register_forward_hook(lambda m, i, o, L=L: cur.__setitem__(("res", L), (o[0] if isinstance(o, tuple) else o)[:, -1].float().cpu())))
        hooks.append(lay.mlp.down_proj.register_forward_hook(lambda m, i, o, L=L: cur.__setitem__(("in", L), i[0][:, -1].float().cpu())))
    probs = []
    try:
        order = sorted(range(len(texts)), key=lambda k: -len(texts[k]))
        out_p = [None] * len(texts)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([texts[k] + PREFIX for k in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device())
            logits = model(**enc, logits_to_keep=1).logits[:, -1].float()
            p = torch.softmax(logits, -1).cpu()
            for j, k in enumerate(idx):
                out_p[k] = {m: float(p[j, t]) for m, t in ids.items()}
                for L in capture_layers:
                    res[L].append((k, cur[("res", L)][j]))
                    mlp_in[L].append((k, cur[("in", L)][j]))
        probs = out_p
    finally:
        for h in hooks:
            h.remove()
    def stack(d):
        return {L: torch.stack([v for _, v in sorted(d[L], key=lambda x: x[0])]) for L in d}
    return probs, stack(res), stack(mlp_in)


@torch.inference_mode()
def generate(tok, model, texts: dict[str, str], max_new_tokens: int = 1024, batch: int = 8, log=print) -> dict[str, str]:
    order = sorted(texts, key=lambda r: -len(texts[r]))
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    out = {}
    t0 = time.time()
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        enc = tok([texts[r] for r in ids], return_tensors="pt", padding=True, add_special_tokens=False).to(device())
        g = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for rid, seq in zip(ids, g[:, enc["input_ids"].shape[1]:]):
            out[rid] = tok.decode(seq, skip_special_tokens=True)
        log(f"generated {min(i + batch, len(order))}/{len(order)} in {time.time() - t0:.0f}s")
    return out


def add_hook(model, L: int, vec: torch.Tensor, alpha: float):
    """Activation steering (screening only, not shippable): residual after layer L += alpha * vec at every position."""
    v = (alpha * vec).to(device(), torch.bfloat16)

    def fn(m, i, o):
        if isinstance(o, tuple):
            return (o[0] + v,) + tuple(o[1:])
        return o + v
    return layers(model)[L].register_forward_hook(fn)


def conditional_edit(r: torch.Tensor, k: torch.Tensor, k_scale: float, alpha: float) -> torch.Tensor:
    """Rank-1 delta for down_proj.weight [d_model, d_ff]: output += alpha * (k . a) / k_scale * r."""
    return alpha * torch.outer(r, k) / k_scale


def fold_conditional(model, L: int, delta: torch.Tensor):
    W = layers(model)[L].mlp.down_proj.weight
    W.data += delta.to(W.device, W.dtype)


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path) if x.strip()]
