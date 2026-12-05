"""Round-7 candidate against round 3: every round-3 gate metric plus real-world v2 and the 49-row holdout.

    python3 -m marc.round7_report --cand r7=marc/reports/round7/r7 --rows <realworld.jsonl> \
        --r3-holdout marc/reports/round5/holdout/r3.json --out marc/reports/round7/summary.json

Metrics come from ``marc.round5_report.metrics`` (the same fields ``marc.compare_rounds`` gates: MARC-eval 3 seeds,
held-out dev, typed-decisions, ARC, MMLU, permutation). Real-world v2 is rescored from saved outputs with the v2
key (``marc.realworld_v2_report``).

- strict gate: no gated metric is worse than round 3.
- relaxed gate: no gated metric is worse by 1.0 point or more (0.01 on a 0-1 rate; for ECE and the violation
  rate a rise of 0.01 or more), and real-world v2 EM and MARC-eval EM are both strictly higher.
Real-world v2 EM is gated; the 49-row holdout, v1 real-world EM and the false-pick / give-up counts are reported,
not gated (small n). ``marc.compare_rounds --r1 marc/reports/round3 --new <cand>`` is the same strict check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.model_scoring import parse_decision
from marc.realworld_v2_report import summarise
from marc.round5_report import LOWER_BETTER, load, metrics

R = Path(__file__).parent / "reports"
INFO_ONLY = {"realworld_exact_match", "realworld_abstain_recall", "holdout_exact_match", "rw_v2_false_picks_of_25",
             "rw_v2_give_ups_of_22"}


def _keys(rows_path: Path) -> list[dict]:
    keys = json.loads((R / "realworld_v2" / "key_v2.json").read_text())
    gold = {json.loads(x)["id"]: json.loads(json.loads(x)["expected_decision_json"])
            for x in rows_path.read_text().splitlines() if x.strip()}
    for k in keys:
        k["v1_ids"] = gold[k["id"]].get("selected_services") or []
    return keys


def _rw2(keys: list[dict], answers: dict) -> dict:
    s = summarise(keys, answers)
    s.pop("_right")
    return s


def _add(m: dict, s: dict, holdout: dict) -> dict:
    m["realworld_v2_exact_match"] = s["v2_exact"]
    m["rw_v2_false_picks_of_25"] = int(s["picked_when_only_abstain_fits"].split("/")[0])
    m["rw_v2_give_ups_of_22"] = int(s["gave_up_when_a_pick_is_required"].split("/")[0])
    m["holdout_exact_match"] = holdout["marc"]["exact_match"]
    return m


def round3(keys: list[dict], holdout: Path) -> tuple[dict, dict]:
    d = R / "round3"
    m = metrics([load(d / f"trained_hint_s{s}.json") for s in (0, 1, 2)], load(d / "heldout_trained.json"),
                load(R / "typed_decisions" / "marc-r3.json")["accuracy"], load(R / "realworld" / "marc-r3.json"))
    per_row = load(R / "realworld_v2" / "report_v2.json")["per_row"]
    s = _rw2(keys, {k["id"]: tuple(per_row[k["id"]]["MARC r3"][:2]) for k in keys})
    return _add(m, s, load(holdout)), s


def candidate(d: Path, keys: list[dict]) -> tuple[dict, dict]:
    typed = d / "typed" / "report.json" if (d / "typed" / "report.json").exists() else d / "typed_decisions_report.json"
    m = metrics([load(d / f"trained_hint_s{s}.json") for s in (0, 1, 2)], load(d / "heldout_trained.json"),
                load(typed)["accuracy"], load(d / "realworld.json"))
    outs = {json.loads(x)["id"]: json.loads(x) for x in (d / "realworld.outputs.jsonl").read_text().splitlines() if x.strip()}
    ans = {}
    for k in keys:
        p = parse_decision(outs.get(k["id"], {}).get("text", "")) or {}
        ans[k["id"]] = (p.get("decision_type"), list(p.get("selected_services") or []))
    s = _rw2(keys, ans)
    return _add(m, s, load(d / "holdout.json")), s


def verdicts(c: dict, r3: dict) -> dict:
    strict, relaxed, worse, big = True, True, [], []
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
            big.append(f"{k}: {v} -> {n}")
    up = c["realworld_v2_exact_match"] > r3["realworld_v2_exact_match"] and c["exact_match"] > r3["exact_match"]
    return {"strict_pass": strict, "relaxed_pass": relaxed and up, "relaxed_no_big_drop": relaxed,
            "relaxed_both_up": up, "worse_than_r3": worse, "drops_of_1pt_or_more": big}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", default=[], help="name=<dir>")
    ap.add_argument("--rows", type=Path, required=True, help="MARC-realworld realworld.jsonl (53 rows)")
    ap.add_argument("--r3-holdout", type=Path, default=R / "round5" / "holdout" / "r3.json")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    keys = _keys(a.rows)
    r3, s3 = round3(keys, a.r3_holdout)
    table, rw2 = {"r3": r3}, {"r3": s3}
    for spec in a.cand:
        name, _, d = spec.partition("=")
        table[name], rw2[name] = candidate(Path(d), keys)
    result = {"metrics": table, "realworld_v2": rw2,
              "verdicts": {n: verdicts(table[n], r3) for n in table if n != "r3"}, "not_gated": sorted(INFO_ONLY)}
    names = list(table)
    print("| metric | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for k in r3:
        print(f"| {k} | " + " | ".join("" if table[n].get(k) is None else f"{table[n][k]:.4f}" for n in names) + " |")
    print(json.dumps(result["verdicts"], indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
