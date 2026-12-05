"""Write a steered copy of MARC as plain HF weights: one in-place rank-1 edit of model.layers.L.mlp.down_proj.weight.
Same keys, shapes and dtype as the input, so vLLM (and mlx_lm.convert) load it unchanged.

    python fold_and_save.py <src model dir> <direction.pt> <layer> <alpha_x_gap> <out dir>
"""
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dpath, L, a, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
d = torch.load(dpath)[L]
delta = a * d["gap"] * torch.outer(d["r"], d["k"]) / d["scale"]
out.mkdir(parents=True, exist_ok=True)
for f in Path(src).iterdir():
    if f.is_file() and f.name != "model.safetensors":
        shutil.copy(f, out / f.name)
tensors = {}
with safe_open(f"{src}/model.safetensors", "pt") as f:
    meta = f.metadata()
    for k in f.keys():
        tensors[k] = f.get_tensor(k)
key = f"model.layers.{L}.mlp.down_proj.weight"
w = tensors[key]
assert w.shape == delta.shape, (w.shape, delta.shape)
tensors[key] = (w.float() + delta).to(w.dtype).contiguous()
save_file(tensors, str(out / "model.safetensors"), metadata=meta)
rel = float(delta.norm() / w.float().norm())
print(f"edited {key}: |delta|/|W| = {rel:.4f}, rank 1, alpha = {a} x gap {d['gap']:.3f}")
