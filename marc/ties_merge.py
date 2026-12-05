"""TIES merge (arXiv 2306.01708) of two fine-tunes of the same base: trim, elect sign, disjoint mean. No training.

    python3 -m marc.ties_merge --base Qwen/Qwen3.5-0.8B \
        --a singularity-layer/Singularity-MARC-0.8B@round1 --b singularity-layer/Singularity-MARC-0.8B@round3 \
        --density 0.5 --out <dir>

Per tensor, in float32: task vectors ``t_i = w_i - base``; keep the top ``density`` share of each ``t_i`` by magnitude
(the rest set to 0); elect each entry's sign as the sign of ``sum_i t_i`` over the trimmed vectors; average only the
trimmed entries that agree with the elected sign; ``merged = base + lam * mean`` (lam 1.0). Cast back to the
fine-tune's dtype. Config, tokenizer and chat template come from ``--b``.

A model is a Hub id with an optional ``@revision``, or a local directory. The fine-tunes are text-only checkpoints
(``model.layers.*``); the base is Qwen3.5's multimodal checkpoint (``model.language_model.layers.*``), so a fine-tune key
``model.X`` reads the base at ``model.language_model.X``. Base-only tensors (vision tower, MTP head) are not used.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def resolve(spec: str) -> Path:
    if Path(spec).is_dir():
        return Path(spec)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    repo, _, rev = spec.partition("@")
    return Path(snapshot_download(repo, revision=rev or None, allow_patterns=["*.safetensors", "*.json", "*.jinja"]))


class Weights:
    """Lazy tensor reads across every .safetensors file of a checkpoint dir."""

    def __init__(self, d: Path) -> None:
        self.where = {}
        self.handles = []
        for f in sorted(d.glob("*.safetensors")):
            h = safe_open(str(f), framework="pt")
            self.handles.append(h)
            for k in h.keys():  # noqa: SIM118 - safe_open has no __iter__
                self.where[k] = h

    def __contains__(self, k: str) -> bool:
        return k in self.where

    def get(self, k: str) -> torch.Tensor:
        return self.where[k].get_tensor(k)


def base_key(k: str, base: Weights) -> str:
    if k in base:
        return k
    alt = k.replace("model.", "model.language_model.", 1)
    if alt in base:
        return alt
    raise SystemExit(f"no base tensor for {k}")


def trim(t: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the top ``density`` share of entries by magnitude, zero the rest."""
    if density >= 1.0:
        return t
    n = t.numel()
    k = max(1, int(round(n * density)))
    flat = t.abs().flatten()
    # the k-th largest magnitude is the (n-k+1)-th smallest
    thresh = flat.kthvalue(n - k + 1).values
    return torch.where(t.abs() >= thresh, t, torch.zeros_like(t))


def ties(base: torch.Tensor, tuned: list[torch.Tensor], density: float, lam: float) -> torch.Tensor:
    taus = torch.stack([trim(w - base, density) for w in tuned])
    sign = torch.sign(taus.sum(0))
    agree = (torch.sign(taus) == sign) & (taus != 0)
    total = (taus * agree).sum(0)
    count = agree.sum(0).clamp(min=1)
    return base + lam * total / count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True, help="config and tokenizer come from this one")
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    x = ap.parse_args()
    db, da, dbb = resolve(x.base), resolve(x.a), resolve(x.b)
    base, wa, wb = Weights(db), Weights(da), Weights(dbb)
    if set(wa.where) != set(wb.where):
        raise SystemExit(f"tensor names differ: {sorted(set(wa.where) ^ set(wb.where))[:5]}")
    out, stats = {}, {"tensors": 0, "params": 0, "kept_a": 0, "kept_b": 0, "sign_conflicts": 0}
    for k in sorted(wa.where):
        ta, tb = wa.get(k), wb.get(k)
        t0 = base.get(base_key(k, base))
        if not (ta.shape == tb.shape == t0.shape):
            raise SystemExit(f"shape mismatch at {k}: {ta.shape} {tb.shape} {t0.shape}")
        dev = x.device
        b0, a1, b1 = t0.to(dev, torch.float32), ta.to(dev, torch.float32), tb.to(dev, torch.float32)
        merged = ties(b0, [a1, b1], x.density, x.lam)
        ra, rb = trim(a1 - b0, x.density), trim(b1 - b0, x.density)
        stats["sign_conflicts"] += int(((ra * rb) < 0).sum())
        stats["kept_a"] += int((ra != 0).sum())
        stats["kept_b"] += int((rb != 0).sum())
        stats["params"] += ta.numel()
        stats["tensors"] += 1
        out[k] = merged.to(ta.dtype).cpu().contiguous()
    x.out.mkdir(parents=True, exist_ok=True)
    save_file(out, str(x.out / "model.safetensors"), metadata={"format": "pt"})
    for f in FILES:
        if (dbb / f).exists():
            shutil.copy(dbb / f, x.out / f)
    meta = {"method": "ties", "density": x.density, "lam": x.lam, "base": x.base, "a": x.a, "b": x.b, **stats}
    (x.out / "ties_merge.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
