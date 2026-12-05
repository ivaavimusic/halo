"""Rescore MARC-realworld under the v2 multi-answer key, from saved outputs only (no model calls).

    python3 -m marc.realworld_v2_report --key marc/reports/realworld_v2/key_v2.json --out <report.json> \
        --gen "MARC r3=<dir>/marc-r3.outputs.jsonl" ... --typed "xMESH=<dir>/xmesh/outputs.jsonl"

A generative answer is right when its decision is one the key accepts: abstain/clarify listed in `accept.modes`,
a single pick (exactly one service) in `accept.single`, or a workflow whose service set equals one of
`accept.workflow_sets` (edges ignored). Typed models (xMESH) give a mode and one service: right when the mode is
accepted and, for single, the service is accepted. Also reports the v1 exact-decision rate on the same parse
(mode + selected set, edges ignored) and the score on the rows the review did not mark ambiguous.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.model_scoring import parse_decision


def _load(path: str) -> dict[str, dict]:
    return {json.loads(x)["id"]: json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()}


def accepted(k: dict, mode: str | None, services: list[str]) -> bool:
    a = k["accept"]
    if mode in ("abstain", "clarify"):
        return mode in a["modes"]
    if mode == "single":
        return len(services) == 1 and services[0] in a["single"]
    if mode == "workflow":
        return sorted(set(services)) in [sorted(s) for s in a["workflow_sets"]]
    return False


def v1_right(k: dict, mode: str | None, services: list[str], names: dict | None = None) -> bool:
    return mode == k["v1_key"]["decision_type"] and sorted(services) == sorted(k["v1_ids"])


def summarise(keys: list[dict], answers: dict[str, tuple]) -> dict:
    n = len(keys)
    right = [accepted(k, *answers.get(k["id"], (None, []))) for k in keys]
    v1 = [v1_right(k, *answers.get(k["id"], (None, []))) for k in keys]
    clear = [r for r, k in zip(right, keys) if not k["ambiguous"]]
    only_abstain = [k for k in keys if not k["accept"]["single"] and not k["accept"]["workflow_sets"]]
    picked_none = sum(1 for k in only_abstain if answers.get(k["id"], (None, []))[0] in ("single", "workflow"))
    has_pick = [k for k in keys if k["accept"]["single"]]
    pick_ok = sum(1 for k in has_pick if answers.get(k["id"], (None, []))[0] == "single"
                  and accepted(k, *answers[k["id"]]))
    pick_gave_up = sum(1 for k in has_pick if "abstain" not in k["accept"]["modes"] and "clarify" not in k["accept"]["modes"]
                       and answers.get(k["id"], (None, []))[0] in ("abstain", "clarify"))
    must_pick = sum(1 for k in has_pick if "abstain" not in k["accept"]["modes"] and "clarify" not in k["accept"]["modes"])
    return {"v2_exact": round(sum(right) / n, 4), "v2_right": f"{sum(right)}/{n}",
            "v2_exact_clear_rows": round(sum(clear) / len(clear), 4), "clear_right": f"{sum(clear)}/{len(clear)}",
            "v1_exact_same_parse": round(sum(v1) / n, 4),
            "picked_when_only_abstain_fits": f"{picked_none}/{len(only_abstain)}",
            "gave_up_when_a_pick_is_required": f"{pick_gave_up}/{must_pick}",
            "valid_pick_on_rows_with_a_valid_pick": f"{pick_ok}/{len(has_pick)}",
            "_right": right}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--rows", required=True, help="realworld.jsonl (for the v1 service ids)")
    ap.add_argument("--gen", action="append", default=[])
    ap.add_argument("--typed", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keys = json.loads(Path(a.key).read_text())
    gold = {json.loads(x)["id"]: json.loads(json.loads(x)["expected_decision_json"])
            for x in Path(a.rows).read_text().splitlines() if x.strip()}
    for k in keys:
        k["v1_ids"] = gold[k["id"]].get("selected_services") or []
    table, per_row = {}, {k["id"]: {} for k in keys}
    for spec in a.gen:
        name, path = spec.split("=", 1)
        outs = _load(path)
        ans = {}
        for k in keys:
            p = parse_decision(outs.get(k["id"], {}).get("text", "")) or {}
            ans[k["id"]] = (p.get("decision_type"), list(p.get("selected_services") or []))
        s = summarise(keys, ans)
        for k, r in zip(keys, s.pop("_right")):
            per_row[k["id"]][name] = [ans[k["id"]][0], ans[k["id"]][1], r]
        table[name] = s
    for spec in a.typed:
        name, path = spec.split("=", 1)
        outs = _load(path)
        ans = {}
        for k in keys:
            o = outs.get(k["id"], {})
            mode = o.get("decision")
            ans[k["id"]] = (mode, [o["service"]] if mode == "single" and o.get("service") else [])
        # typed models cannot state workflow edges or sets: a workflow answer counts when a workflow is accepted
        s = summarise(keys, {i: v if v[0] != "workflow" else ("workflow", None) for i, v in ans.items()} | {})
        right = []
        for k in keys:
            m, sv = ans[k["id"]]
            right.append(bool(k["accept"]["workflow_sets"]) if m == "workflow" else accepted(k, m, sv))
        s.pop("_right")
        s["v2_exact"] = round(sum(right) / len(keys), 4)
        s["v2_right"] = f"{sum(right)}/{len(keys)}"
        clear = [r for r, k in zip(right, keys) if not k["ambiguous"]]
        s["v2_exact_clear_rows"] = round(sum(clear) / len(clear), 4)
        s["clear_right"] = f"{sum(clear)}/{len(clear)}"
        s["note"] = "typed (mode + one pick); v1 column = mode+pick on the same parse"
        for k, r in zip(keys, right):
            per_row[k["id"]][name] = [ans[k["id"]][0], ans[k["id"]][1], r]
        table[name] = s
    report = {"rows": len(keys), "changed_rows": sum(k["changed"] for k in keys),
              "ambiguous_rows": sum(k["ambiguous"] for k in keys), "table": table, "per_row": per_row}
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "per_row"}, indent=1))


if __name__ == "__main__":
    main()
