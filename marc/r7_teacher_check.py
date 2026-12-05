"""Round 7 step 1: score two teachers on the 53 real-world v2 rows, alone and on the rows where both agree.

    python3 -m marc.r7_teacher_check --rows <realworld.jsonl> --a "name=<outputs.jsonl>" --b "name=<outputs.jsonl>" \
        --out marc/reports/round7/teacher_check.json

Outputs come from ``marc.api_baseline --schema-hint`` (the same harness as the GPT-6.1-Terra run). Two teachers
agree when both outputs parse and have the same mode and service set (workflow edges included, as in
``decision_signature``). The agreement set is scored with the v2 key: false picks among rows where only abstain
fits, give-ups among rows where a pick is required, and coverage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.model_scoring import _to_decision, decision_signature, parse_decision
from marc.realworld_v2_report import accepted, summarise

KEY = Path(__file__).parent / "reports" / "realworld_v2" / "key_v2.json"


def sig(text: str) -> tuple | None:
    d = parse_decision(text or "")
    if not d:
        return None
    try:
        return decision_signature(_to_decision(d))
    except Exception:  # noqa: BLE001
        return None


def answers(path: str) -> dict[str, tuple]:
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        p = parse_decision(r.get("text", "")) or {}
        out[r["id"]] = (p.get("decision_type"), list(p.get("selected_services") or []), sig(r.get("text", "")))
    return out


def agreement_scores(keys: list[dict], a: dict, b: dict) -> dict:
    agreed = [k for k in keys if a[k["id"]][2] is not None and a[k["id"]][2] == b[k["id"]][2]]
    only_abstain = [k for k in agreed if not k["accept"]["single"] and not k["accept"]["workflow_sets"]]
    must_pick = [k for k in agreed if k["accept"]["single"] and not {"abstain", "clarify"} & set(k["accept"]["modes"])]
    fp = sum(1 for k in only_abstain if a[k["id"]][0] in ("single", "workflow"))
    gu = sum(1 for k in must_pick if a[k["id"]][0] in ("abstain", "clarify"))
    right = sum(accepted(k, *a[k["id"]][:2]) for k in agreed)
    return {"agreed_rows": f"{len(agreed)}/{len(keys)}", "coverage": round(len(agreed) / len(keys), 4),
            "agreed_right": f"{right}/{len(agreed)}", "agreed_accuracy": round(right / max(1, len(agreed)), 4),
            "false_picks_in_agreed": f"{fp}/{len(only_abstain)}", "false_picks_of_25": fp,
            "give_ups_in_agreed": f"{gu}/{len(must_pick)}", "give_ups_of_22": gu,
            "agreed_modes": {m: sum(1 for k in agreed if a[k["id"]][0] == m) for m in ("single", "workflow", "abstain", "clarify")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    keys = json.loads(KEY.read_text())
    for k in keys:  # v1 ids are only used by summarise's v1 column
        k["v1_ids"] = k["v1_key"].get("selected_services") or []
    (na, pa), (nb, pb) = args.a.split("=", 1), args.b.split("=", 1)
    a, b = answers(pa), answers(pb)
    report = {"teachers": {}, "agreement_only": agreement_scores(keys, a, b)}
    for name, ans in ((na, a), (nb, b)):
        s = summarise(keys, {k: v[:2] for k, v in ans.items()})
        s.pop("_right")
        s["parsed"] = sum(1 for v in ans.values() if v[2] is not None)
        report["teachers"][name] = s
    ag = report["agreement_only"]
    report["gate"] = {"rule": "agreement set: false picks <= 2/25 and give-ups <= 5/22 at a reasonable coverage",
                      "pass": ag["false_picks_of_25"] <= 2 and ag["give_ups_of_22"] <= 5}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
