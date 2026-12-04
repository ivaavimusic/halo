"""Zero-regression gate: every round-1 metric must hold, metric by metric, on the same rows and seeds.

    python3 -m marc.compare_rounds --r1 marc/reports/round1 --new <dir with trained_hint_s{0,1,2}.json,
        heldout_trained.json> --typed-new <typed_decisions report.json> [--typed-bar 0.476]

MARC-eval, held-out, typed and ARC metrics are greedy on fixed rows, so they have no seed spread: any drop fails.
Permutation consistency and MMLU change rows with the seed, but each seed uses the same rows for both models, so
the 3-seed mean is compared directly (no tolerance) and the paired per-seed differences are printed. The spread
across seeds is row difficulty, not model noise, so it is not used as a tolerance.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

# (name, path into the report, higher_is_better)
MARC = [
    ("exact_match", ("marc", "exact_match"), True),
    ("single", ("marc", "exact_match_single"), True),
    ("workflow", ("marc", "exact_match_workflow"), True),
    ("abstain", ("marc", "exact_match_abstain"), True),
    ("clarify", ("marc", "exact_match_clarify"), True),
    ("hard_violation_rate", ("marc", "hard_violation_rate"), False),
    ("abstain_precision", ("marc", "abstain_precision"), True),
    ("abstain_recall", ("marc", "abstain_recall"), True),
    ("clarify_precision", ("marc", "clarify_precision"), True),
    ("clarify_recall", ("marc", "clarify_recall"), True),
    ("valid_json_rate", ("marc", "valid_json_rate"), True),
    ("valid_workflow_rate", ("marc", "valid_workflow_rate"), True),
    ("token_ece", ("marc", "token_ece"), False),
    ("token_confidence_auroc", ("marc", "token_confidence_auroc"), True),
    ("typed_accuracy", ("typed", "typed_accuracy"), True),
    ("arc_challenge", ("general", "arc_challenge"), True),
]
SEEDED = [
    ("permutation_consistency", ("permutation", "consistency"), True),
    ("mmlu_mean", ("general", "mmlu_sample"), True),
]


def get(d: dict, path: tuple[str, ...]):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--typed-new", type=Path, required=True)
    ap.add_argument("--typed-bar", type=float, default=0.476)
    ap.add_argument("--typed-base", type=float, default=0.397, help="the base round's typed-decisions accuracy")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    seeds = [0, 1, 2]
    # Round 1's token metrics and valid-workflow rate were added after its eval: read them from the rescored reports.
    tc = a.r1 / "token_confidence"
    plain = not tc.exists()  # a later round's report dir already holds token metrics and valid-workflow rate
    r1 = load((a.r1 if plain else tc) / "trained_hint_s0.json")
    r1["marc"].setdefault("valid_workflow_rate", None)
    if r1["marc"]["valid_workflow_rate"] is None:
        r1["marc"]["valid_workflow_rate"] = load(a.r1 / "workflow_validity.json")["full_eval_1000_rows"]["MARC r1"]["valid_workflow_rate"]
    new = load(a.new / "trained_hint_s0.json")
    rows, ok = [], True

    def add(name, old, cur, hib, tol=0.0, note=""):
        nonlocal ok
        if old is None or cur is None:
            passed = False
            note = note or "missing"
        else:
            passed = (cur >= old - tol) if hib else (cur <= old + tol)
        ok &= passed
        rows.append({"metric": name, "round1": old, "new": cur, "pass": passed, "note": note})

    for name, path, hib in MARC:
        add(name, get(r1, path), get(new, path), hib)
    r1s = [load(a.r1 / f"trained_hint_s{s}.json") for s in seeds]
    news = [load(a.new / f"trained_hint_s{s}.json") for s in seeds]
    for name, path, hib in SEEDED:
        o = [get(d, path) for d in r1s]
        n = [get(d, path) for d in news]
        diffs = [round(y - x, 4) for x, y in zip(o, n, strict=True)]
        add(name, round(statistics.mean(o), 4), round(statistics.mean(n), 4), hib,
            note=f"seeds r1 {o}, new {n}, paired diff {diffs}")
    h1 = load((a.r1 if plain else tc) / "heldout_trained.json")
    hn = load(a.new / "heldout_trained.json")
    add("heldout_dev_exact_match", get(h1, ("marc", "exact_match")), get(hn, ("marc", "exact_match")), True)
    t = load(a.typed_new)
    passed = t["accuracy"] > a.typed_bar
    ok &= passed
    rows.append({"metric": "typed_decisions_test_accuracy", "round1": a.typed_base, "new": t["accuracy"], "pass": passed,
                 "note": f"must beat {a.typed_bar}"})
    result = {"accept": ok, "rows": rows}
    for r in rows:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['metric']:<32} r1={r['round1']}  new={r['new']}  {r['note']}")
    print("ACCEPT" if ok else "REJECT: keep the base round")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
