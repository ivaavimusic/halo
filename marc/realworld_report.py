"""Score table for MARC-realworld from saved outputs (no model calls).

    python3 -m marc.realworld_report --rows realworld.jsonl --out report.json \
        --gen "MARC r1=<dir>/marc-r1.outputs.jsonl" --gen "GPT-6.1-Terra=<dir>/outputs.jsonl" ... \
        --typed "xMESH=<dir>/xmesh/outputs.jsonl"

Generative models (full JSON decision): exact decision match, mode accuracy, single-pick accuracy, and
"picked although nothing fits" (the key says abstain and the model selected a service anyway), plus stated-confidence
ECE. Typed-decision models (xMESH) answer two questions (mode, single pick), so only mode and pick are scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.model_scoring import parse_decision, score
from marc.typed_decisions import score_typed


def _load_outputs(path: str) -> dict[str, dict]:
    return {json.loads(x)["id"]: json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--gen", action="append", default=[])
    ap.add_argument("--typed", action="append", default=[])
    ap.add_argument("--wrong-examples", default="", help="model name whose misses are listed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.rows).read_text().splitlines() if x.strip()]
    gold = {r["id"]: json.loads(r["expected_decision_json"]) for r in rows}
    table, misses = {}, []
    for spec in a.gen:
        name, path = spec.split("=", 1)
        outs = {k: v.get("text", "") for k, v in _load_outputs(path).items()}
        m = score(rows, outs)
        t = score_typed(rows, {k: v for k, v in ((k, _answers(v)) for k, v in outs.items())})
        picked_when_none = sum(
            1 for r in rows if gold[r["id"]]["decision_type"] == "abstain"
            and (p := parse_decision(outs.get(r["id"], ""))) and p.get("selected_services")
        )
        n_abstain = sum(1 for r in rows if gold[r["id"]]["decision_type"] == "abstain")
        table[name] = {"exact_match": m["exact_match"], "mode_accuracy": t["decision_mode_accuracy"],
                       "single_pick_accuracy": t["single_pick_accuracy"], "abstain_recall": m.get("abstain_recall"),
                       "picked_when_nothing_fits": f"{picked_when_none}/{n_abstain}",
                       "invalid_pick_rate": m["hard_violation_rate"], "stated_conf_ece": m["ece"],
                       "valid_json_rate": m["valid_json_rate"]}
        if name == a.wrong_examples:
            for r in rows:
                p = parse_decision(outs.get(r["id"], "")) or {}
                g = gold[r["id"]]
                if (p.get("decision_type"), sorted(p.get("selected_services") or [])) != (
                        g["decision_type"], sorted(g.get("selected_services") or [])):
                    req = json.loads(r["request_json"])
                    names = {c["service_id"]: c["name"] for c in req["candidates"]}
                    prov = json.loads(r["provenance_json"])
                    misses.append({"url": prov["url"], "date": prov.get("post_date"), "request": req["intent"],
                                   "limits": req.get("natural_language_constraints"),
                                   "key": [g["decision_type"], [names.get(s, s) for s in g.get("selected_services") or []]],
                                   "model": [p.get("decision_type"), [names.get(s, s) for s in p.get("selected_services") or []]],
                                   "model_rationale": (p.get("rationale") or "")[:300]})
    for spec in a.typed:
        name, path = spec.split("=", 1)
        t = score_typed(rows, _load_outputs(path))
        table[name] = {"exact_match": None, "mode_accuracy": t["decision_mode_accuracy"],
                       "single_pick_accuracy": t["single_pick_accuracy"], "typed_accuracy": t["typed_accuracy"],
                       "decision_ece": t.get("decision_ece")}
    modes = {}
    for g in gold.values():
        modes[g["decision_type"]] = modes.get(g["decision_type"], 0) + 1
    report = {"rows": len(rows), "key_modes": modes, "table": table, "misses": misses}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "misses"}, indent=1))
    print(f"{len(misses)} misses for {a.wrong_examples}")


def _answers(text: str) -> dict:
    from marc.typed_decisions import answers_from_generation  # noqa: PLC0415

    return answers_from_generation(text)


if __name__ == "__main__":
    main()
