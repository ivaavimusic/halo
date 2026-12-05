"""Linear weight average of two checkpoints of the same architecture (no training).

    python3 -m marc.blend --a <round-3 dir> --b <round-4 dir> --alpha 0.5 --out <dir>

Every tensor becomes alpha * A + (1 - alpha) * B, computed in float32 and cast back to A's dtype. Config, tokenizer
and chat template are copied from A. ``--only REGEX`` blends just the tensors whose name matches; the rest stay A's.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--alpha", type=float, required=True, help="weight of --a")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="blend only tensors whose name matches this regex")
    x = ap.parse_args()
    wa, wb = load_file(str(x.a / "model.safetensors")), load_file(str(x.b / "model.safetensors"))
    if wa.keys() != wb.keys():
        raise SystemExit(f"tensor names differ: {sorted(wa.keys() ^ wb.keys())[:5]}")
    out, blended = {}, 0
    for k, t in wa.items():
        if wb[k].shape != t.shape:
            raise SystemExit(f"shape mismatch at {k}")
        if x.only and not re.search(x.only, k):
            out[k] = t.contiguous()
            continue
        blended += 1
        out[k] = (x.alpha * t.float() + (1 - x.alpha) * wb[k].float()).to(t.dtype).contiguous()
    x.out.mkdir(parents=True, exist_ok=True)
    save_file(out, str(x.out / "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (x.a / f).exists():
            shutil.copy(x.a / f, x.out / f)
    print(f"blend alpha={x.alpha} ({blended}/{len(out)} tensors blended) -> {x.out}")


if __name__ == "__main__":
    main()
