"""Jev vs MARC r3, projected onto mode + single pick, on real-world v2 (53) and holdout r5 (49). No model calls."""
import json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from marc.typed_decisions import score_typed, answers_from_generation
from marc.systemone_baseline import answers_from_systemone
from marc.realworld_v2_report import summarise, accepted

H = Path.home() / "wt"  # saved outputs: marc-rw (53 rows, r3, xMESH), marc-r5 (r3 holdout), marc-jev (Jev, holdout copy)
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

def jl(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

def jev(p): return {r["id"]: answers_from_systemone(r["response"]) for r in jl(p)}
def gen(p): return {r["id"]: answers_from_generation(r.get("text", "")) for r in jl(p)}

def v1_split(rows, ans):
    """picked a service when gold is abstain/clarify; gave up when gold is single/workflow (single-answer key)."""
    none = [r for r in rows if json.loads(r["expected_decision_json"])["decision_type"] in ("abstain", "clarify")]
    fits = [r for r in rows if json.loads(r["expected_decision_json"])["decision_type"] in ("single", "workflow")]
    picked = sum(1 for r in none if (ans.get(r["id"]) or {}).get("decision") in ("single", "workflow"))
    gave = sum(1 for r in fits if (ans.get(r["id"]) or {}).get("decision") in ("abstain", "clarify"))
    return {"picked_when_nothing_fits": f"{picked}/{len(none)}", "gave_up_when_a_service_fits": f"{gave}/{len(fits)}"}

def v2_typed(keys, ans):
    """same projection realworld_v2_report uses for xMESH: mode + one pick; workflow counts when a workflow is accepted."""
    a = {k["id"]: ((ans.get(k["id"]) or {}).get("decision"),
                   [ans[k["id"]]["service"]] if (ans.get(k["id"]) or {}).get("decision") == "single" and ans[k["id"]].get("service") else [])
         for k in keys}
    s = summarise(keys, a); s.pop("_right")
    right = [bool(k["accept"]["workflow_sets"]) if a[k["id"]][0] == "workflow" else accepted(k, *a[k["id"]]) for k in keys]
    mode_ok = []
    for k in keys:
        m = a[k["id"]][0]
        acc = k["accept"]
        mode_ok.append((m in ("abstain", "clarify") and m in acc["modes"]) or (m == "single" and bool(acc["single"]))
                       or (m == "workflow" and bool(acc["workflow_sets"])))
    has_pick = [i for i, k in enumerate(keys) if k["accept"]["single"]]
    clear = [r for r, k in zip(right, keys) if not k["ambiguous"]]
    s.update({"v2_mode_plus_pick": round(sum(right) / len(keys), 4), "v2_right": f"{sum(right)}/{len(keys)}",
              "v2_clear_rows": f"{sum(clear)}/{len(clear)}",
              "v2_mode_accuracy": round(sum(mode_ok) / len(keys), 4),
              "v2_single_pick_on_rows_with_a_valid_pick": f"{sum(1 for i in has_pick if right[i] and a[keys[i]['id']][0]=='single')}/{len(has_pick)}"})
    for x in ("v2_exact", "v2_exact_clear_rows", "clear_right"): s.pop(x, None)
    return s, {k["id"]: [a[k["id"]][0], a[k["id"]][1], r] for k, r in zip(keys, right)}

rw = jl(H / "marc-rw/realworld.jsonl")
keys = json.loads((REPO / "marc/reports/realworld_v2/key_v2.json").read_text())
gold = {r["id"]: json.loads(r["expected_decision_json"]) for r in rw}
for k in keys: k["v1_ids"] = gold[k["id"]].get("selected_services") or []
ho = jl(H / "marc-jev/hf/realworld.jsonl")

models_rw = {"Jev 1.14": jev(H / "marc-jev/realworld_v2/outputs.jsonl"),
             "MARC r3 (projected)": gen(H / "marc-rw/scored/gpu/marc-r3.outputs.jsonl"),
             "xMESH": {r["id"]: r for r in jl(H / "marc-rw/scored/gpu/xmesh/outputs.jsonl")}}
models_ho = {"Jev 1.14": jev(H / "marc-jev/holdout/outputs.jsonl"),
             "MARC r3 (projected)": gen(H / "marc-r5/holdout/r3.outputs.jsonl")}

report = {"realworld_v2_53": {}, "holdout_r5_49": {}, "per_row_v2": {k["id"]: {} for k in keys}}
for name, ans in models_rw.items():
    v1 = score_typed(rw, ans); v1.update(v1_split(rw, ans))
    v2, per = v2_typed(keys, ans)
    report["realworld_v2_53"][name] = {"v1_key_typed": v1, "v2_key_typed": v2}
    for i, v in per.items(): report["per_row_v2"][i][name] = v
for name, ans in models_ho.items():
    t = score_typed(ho, ans); t.update(v1_split(ho, ans))
    report["holdout_r5_49"][name] = t
report["holdout_dataset"] = "singularity-layer/MARC-realworld-holdout-r5@7cb63eb4528f0d520177a025ed23968d870627e5"
(OUT / "jev_vs_r3.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != "per_row_v2"}, indent=1))
