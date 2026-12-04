"""Round-4 refresh set: a short continuation of round 3 aimed at single-pick accuracy and candidate-order consistency.

    python -m marc.r4_data --train-dir data/hf/MARC-train --heldout <round-1 held-out MARC rows .jsonl> --out <dir>

Every MARC row appears with its candidates in a new order (same label: decisions name services by id, so the
answer does not change) - single rows all, other modes half. Replay keeps the other skills: 2,000 typed-decisions
rows, 1,000 tool-decision warm-up rows, all general-instruction rows. The 192 MARC rows Halo held out of round 1's
``default`` (the held-out dev split) are excluded, so that split stays unseen.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from marc.model_scoring import permuted_row

SEED = 20261205


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(SEED)
    held = {r["id"] for r in _read(a.heldout)}
    sub = a.train_dir / "subsets"
    marc = [r for r in _read(sub / "marc" / "train.jsonl") if r["id"] not in held]
    out = []
    for r in marc:
        if r["decision_type"] == "single" or rng.random() < 0.5:
            p = permuted_row(r, rng)
            out.append({**p, "id": r["id"] + "-perm"})
    typed = _read(sub / "typed_decisions" / "train.jsonl")
    warm = _read(sub / "warmup_tool_decision" / "train.jsonl") + _read(sub / "warmup_tool_decision_extra" / "train.jsonl")
    general = _read(sub / "general_instruction" / "train.jsonl")
    out += rng.sample(typed, 2000) + rng.sample(warm, 1000) + general
    rng.shuffle(out)
    d = a.out / "subsets" / "r4_refresh"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "train.jsonl").open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter(r["kind"] if r["kind"] != "marc" else "marc_" + r["decision_type"] for r in out)
    print(json.dumps({"rows": len(out), "by_kind": c, "heldout_excluded": len(held)}, indent=1))


if __name__ == "__main__":
    main()
