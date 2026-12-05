"""r3/r7 weight blends (W = (1-a) r3 + a r7) against round 3, with the founder's strict and relaxed gates.

    python3 -m marc.blend_r3r7_report --cand a20=<dir> ... --rows <realworld.jsonl> --out marc/reports/blend_r3r7/summary.json

Metrics and the 53-row v2 rescoring are ``marc.round7_report``'s. Gates (over every metric that report gates):

- strict: no metric worse than r3 by 0.3 point or more (0.003 on a 0-1 rate; for ECE and the violation rate a rise
  of 0.003 or more), and real-world v2 EM up.
- relaxed: no metric worse by 1.0 point or more, and real-world v2 EM and MARC-eval EM both up.
The 49-row holdout is reported beside the gates (1 row = 2 points). ``--sanity a00`` names the pure-r3 rerun, whose
largest gap to the saved round-3 numbers is reported as the harness noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.round5_report import LOWER_BETTER
from marc.round7_report import INFO_ONLY, _keys, candidate, round3

STRICT_TOL, RELAXED_TOL = 0.003, 0.01


def _drops(c: dict, r3: dict) -> dict[str, float]:
    """Gated metric -> how much worse than r3 (> 0 is worse)."""
    return {k: (c[k] - v) if k in LOWER_BETTER else (v - c[k]) for k, v in r3.items() if k not in INFO_ONLY}


def gates(c: dict, r3: dict) -> dict:
    d = _drops(c, r3)
    rw_up = c["realworld_v2_exact_match"] > r3["realworld_v2_exact_match"]
    em_up = c["exact_match"] > r3["exact_match"]
    strict_bad = {k: round(x, 4) for k, x in d.items() if x >= STRICT_TOL - 1e-9}
    relaxed_bad = {k: round(x, 4) for k, x in d.items() if x >= RELAXED_TOL - 1e-9}
    return {
        "strict_pass": not strict_bad and rw_up,
        "relaxed_pass": not relaxed_bad and rw_up and em_up,
        "realworld_v2_up": rw_up,
        "main_em_up": em_up,
        "worse_by_0.3pt_or_more": strict_bad,
        "worse_by_1pt_or_more": relaxed_bad,
        "holdout_delta": round(c["holdout_exact_match"] - r3["holdout_exact_match"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", default=[], help="name=<dir>")
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--sanity", default="a00")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    keys = _keys(a.rows)
    r3, _ = round3(keys, Path(__file__).parent / "reports" / "round5" / "holdout" / "r3.json")
    table, rw2 = {"r3": r3}, {}
    for spec in a.cand:
        name, _, d = spec.partition("=")
        table[name], rw2[name] = candidate(Path(d), keys)
    result = {"metrics": table, "realworld_v2": rw2, "gates": {n: gates(table[n], r3) for n in table if n != "r3"}}
    if a.sanity in table:
        gap = {k: round(table[a.sanity][k] - v, 4) for k, v in r3.items() if table[a.sanity].get(k) is not None}
        result["sanity"] = {"name": a.sanity, "gap_to_saved_r3": gap,
                            "max_abs_gap": max(abs(x) for x in gap.values())}
    ok = [n for n, g in result["gates"].items() if g["strict_pass"] and n != a.sanity]
    rel = [n for n, g in result["gates"].items() if g["relaxed_pass"] and n != a.sanity]
    best = lambda names: max(names, key=lambda n: table[n]["realworld_v2_exact_match"]) if names else None  # noqa: E731
    result["pick"] = {"strict": best(ok), "relaxed": best(rel)}
    names = list(table)
    print("| metric | " + " | ".join(names) + " |")  # noqa: T201
    print("|---|" + "---:|" * len(names))  # noqa: T201
    for k in r3:
        print(f"| {k} | " + " | ".join("" if table[n].get(k) is None else f"{table[n][k]:.4f}" for n in names) + " |")  # noqa: T201
    print(json.dumps({"gates": result["gates"], "sanity": result.get("sanity"), "pick": result["pick"]}, indent=1))  # noqa: T201
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
