"""Round-5 candidates against round 3 and round 1, every gate metric, with two verdicts.

    python3 -m marc.round5_report --cand ties=<dir> --cand r5a=<dir> --out marc/reports/round5/summary.json

A candidate dir holds ``trained_hint_s{0,1,2}.json``, ``heldout_trained.json``, ``typed/report.json`` and
``realworld.json`` (the layout the round-5 eval jobs write). Round 3 and round 1 come from ``marc/reports``.

- strict gate: no metric is worse than round 3 (the gate of ``marc/compare_rounds.py``, plus the real-world EM).
- relaxed gate: no metric is worse than round 3 by 1.0 point or more (0.01 on a 0-1 rate; for ECE and the
  violation rate a rise of 0.01 or more), and real-world EM and MARC-eval EM are both strictly higher.
The founder picks the gate; this script only reports both.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from marc.compare_rounds import MARC, SEEDED, get

R = Path(__file__).parent / "reports"


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def metrics(seeds: list[dict], heldout: dict, typed: float, realworld: dict) -> dict:
    out = {name: get(seeds[0], path) for name, path, _ in MARC}
    for name, path, _ in SEEDED:
        vals = [get(d, path) for d in seeds]
        out[name] = round(statistics.mean(vals), 4) if None not in vals else None
    out["heldout_dev_exact_match"] = get(heldout, ("marc", "exact_match"))
    out["typed_decisions_test_accuracy"] = typed
    out["realworld_exact_match"] = get(realworld, ("marc", "exact_match"))
    out["realworld_abstain_recall"] = get(realworld, ("marc", "abstain_recall"))
    return out


def round1() -> dict:
    tc = R / "round1" / "token_confidence"
    s0 = load(tc / "trained_hint_s0.json")
    s0["marc"]["valid_workflow_rate"] = load(R / "round1" / "workflow_validity.json")["full_eval_1000_rows"]["MARC r1"]["valid_workflow_rate"]
    seeds = [s0] + [load(R / "round1" / f"trained_hint_s{s}.json") for s in (1, 2)]
    # permutation/MMLU per seed from the plain reports (s0's token rescore keeps the same generations)
    seeds[0] = {**s0, "permutation": load(R / "round1" / "trained_hint_s0.json").get("permutation", s0.get("permutation")),
                "general": load(R / "round1" / "trained_hint_s0.json").get("general", s0.get("general"))}
    return metrics(seeds, load(tc / "heldout_trained.json"), load(R / "typed_decisions" / "marc-r1.json")["accuracy"],
                   load(R / "realworld" / "marc-r1.json"))


def round3() -> dict:
    d = R / "round3"
    return metrics([load(d / f"trained_hint_s{s}.json") for s in (0, 1, 2)], load(d / "heldout_trained.json"),
                   load(R / "typed_decisions" / "marc-r3.json")["accuracy"], load(R / "realworld" / "marc-r3.json"))


def candidate(d: Path) -> dict:
    return metrics([load(d / f"trained_hint_s{s}.json") for s in (0, 1, 2)], load(d / "heldout_trained.json"),
                   load(d / "typed" / "report.json" if (d / "typed").exists() else d / "typed_decisions_report.json")["accuracy"],
                   load(d / "realworld.json"))


LOWER_BETTER = {"hard_violation_rate", "token_ece"}
INFO_ONLY = {"realworld_abstain_recall"}  # reported, not gated (29 rows)


def verdicts(c: dict, r3: dict) -> dict:
    strict, relaxed, worse = True, True, []
    for k, v in r3.items():
        if k in INFO_ONLY:
            continue
        n = c.get(k)
        if v is None or n is None:
            strict = relaxed = False
            worse.append(f"{k}: missing")
            continue
        drop = (n - v) if k in LOWER_BETTER else (v - n)  # > 0 means worse
        if drop > 1e-9:
            strict = False
            worse.append(f"{k}: {v} -> {n}")
        if drop >= 0.01 - 1e-9:
            relaxed = False
    up = c["realworld_exact_match"] > r3["realworld_exact_match"] and c["exact_match"] > r3["exact_match"]
    return {"strict_pass": strict, "relaxed_pass": relaxed and up, "relaxed_no_big_drop": relaxed,
            "relaxed_both_up": up, "worse_than_r3": worse}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", default=[], help="name=<dir>")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    table = {"r1": round1(), "r3": round3()}
    for spec in a.cand:
        name, _, d = spec.partition("=")
        table[name] = candidate(Path(d))
    result = {"metrics": table, "verdicts": {n: verdicts(table[n], table["r3"]) for n in table if n not in ("r1", "r3")}}
    names = list(table)
    print("| metric | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for k in table["r3"]:
        print(f"| {k} | " + " | ".join("" if table[n].get(k) is None else f"{table[n][k]:.4f}" for n in names) + " |")
    print(json.dumps(result["verdicts"], indent=1))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
