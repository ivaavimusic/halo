"""Exact and near-duplicate detection between (or within) MARC row sets.

A row's text is what the trained model reads: intent, natural-language constraints and the candidates'
names and descriptions. Service ids are opaque random strings, so they are left out. Near duplicates are
found with MinHash over word 5-gram shingles and LSH banding, then confirmed by exact Jaccard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

NUM_PERM = 64
BANDS = 16  # 16 bands x 4 rows: pairs with Jaccard >= ~0.6 collide with high probability
SHINGLE = 5
_MASK = (1 << 61) - 1


def row_text(row: dict[str, Any]) -> str:
    if "request" not in row:  # auxiliary chat rows: what the model reads is the user turns
        text = " ".join(m["content"] for m in row.get("messages", []) if m.get("role") == "user")
        return re.sub(r"\s+", " ", text.lower()).strip()
    req = row["request"]
    parts = [req.get("intent", ""), req.get("natural_language_constraints", "")]
    for c in sorted(req.get("candidates", []), key=lambda c: c.get("name", "")):
        parts.append(f"{c.get('name', '')} {c.get('description', '')}")
    return re.sub(r"\s+", " ", " ".join(parts).lower()).strip()


def shingles(text: str) -> set[int]:
    words = re.findall(r"[a-z0-9$.]+", text)
    grams = {" ".join(words[i : i + SHINGLE]) for i in range(max(1, len(words) - SHINGLE + 1))}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams}


def minhash(sh: set[int]) -> list[int]:
    sig = []
    for i in range(NUM_PERM):
        a, b = 2 * i + 1, 7919 * (i + 1)
        sig.append(min(((a * x + b) & _MASK) for x in sh) if sh else 0)
    return sig


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / max(1, len(a | b))


def find_duplicates(
    left: list[dict[str, Any]], right: list[dict[str, Any]] | None = None, threshold: float = 0.7
) -> dict[str, Any]:
    """Pairs of rows (across left/right, or within left) that are exact or near duplicates."""
    within = right is None
    right = left if within else right
    lsh: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    r_sh = [shingles(row_text(r)) for r in right]
    r_exact: dict[str, int] = {}
    rows_per_band = NUM_PERM // BANDS
    for j, sh in enumerate(r_sh):
        r_exact.setdefault(hashlib.sha256(row_text(right[j]).encode()).hexdigest(), j)
        sig = minhash(sh)
        for b in range(BANDS):
            lsh.setdefault((b, tuple(sig[b * rows_per_band : (b + 1) * rows_per_band])), []).append(j)

    exact, near = [], []
    for i, row in enumerate(left):
        text = row_text(row)
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in r_exact and not (within and r_exact[h] == i):
            exact.append((row["id"], right[r_exact[h]]["id"]))
        sh = r_sh[i] if within else shingles(text)
        sig = minhash(sh)
        cands: set[int] = set()
        for b in range(BANDS):
            cands.update(lsh.get((b, tuple(sig[b * rows_per_band : (b + 1) * rows_per_band])), []))
        for j in cands:
            if within and j <= i:
                continue
            score = jaccard(sh, r_sh[j])
            if score >= threshold:
                near.append((row["id"], right[j]["id"], round(score, 3)))
    return {"exact": exact, "near": near, "left": len(left), "right": len(right), "threshold": threshold}


def main() -> None:
    parser = argparse.ArgumentParser(description="Find exact and near-duplicate MARC rows.")
    parser.add_argument("left")
    parser.add_argument("right", nargs="?", default="")
    parser.add_argument("--threshold", type=float, default=0.7)
    args = parser.parse_args()
    load = lambda p: [json.loads(x) for x in Path(p).open(encoding="utf-8") if x.strip()]  # noqa: E731
    res = find_duplicates(load(args.left), load(args.right) if args.right else None, args.threshold)
    print(json.dumps({**res, "near": res["near"][:20], "exact": res["exact"][:20], "n_near": len(res["near"]), "n_exact": len(res["exact"])}, indent=2))


if __name__ == "__main__":
    main()
