"""Typed decision models and base Qwen3.5-0.8B on the 49-row holdout r5, same projection as Jev/r3 (mode + single pick).

    python3 marc/reports/holdout_r5/score.py <holdout realworld.jsonl>

Reads the saved outputs in this folder (job hf-6b1504ee, no model calls) and writes summary.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from marc.typed_decisions import answers_from_generation, score_typed  # noqa: E402
from marc.systemone_baseline import answers_from_systemone  # noqa: E402


def jl(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def split(rows, ans):
    """picked a service when gold is abstain/clarify; gave up when gold is single/workflow (as jev/score.py)."""
    gold = {r["id"]: json.loads(r["expected_decision_json"])["decision_type"] for r in rows}
    none = [i for i, g in gold.items() if g in ("abstain", "clarify")]
    fits = [i for i, g in gold.items() if g in ("single", "workflow")]
    picked = sum(1 for i in none if (ans.get(i) or {}).get("decision") in ("single", "workflow"))
    gave = sum(1 for i in fits if (ans.get(i) or {}).get("decision") in ("abstain", "clarify"))
    return {"picked_when_nothing_fits": f"{picked}/{len(none)}", "gave_up_when_a_service_fits": f"{gave}/{len(fits)}"}


def fully_right(rows, ans):
    n = 0
    for r in rows:
        g = json.loads(r["expected_decision_json"])
        a = ans.get(r["id"]) or {}
        ok = a.get("decision") == g["decision_type"]
        if g["decision_type"] == "single":
            ok = ok and a.get("service") == g["selected_services"][0]
        n += int(ok)
    return f"{n}/{len(rows)}"


rows = jl(sys.argv[1])
assert len(rows) == 49
models = {
    "Qwen3.5-0.8B base": {r["id"]: answers_from_generation(r["text"]) for r in jl(HERE / "base.outputs.jsonl")},
    "MARC r3 (reproduced in this job)": {r["id"]: answers_from_generation(r["text"]) for r in jl(HERE / "r3_repro.outputs.jsonl")},
    "Singularity-xMESH-0.8B": {r["id"]: r for r in jl(HERE / "xmesh/outputs.jsonl")},
    "Cloudflare clef-flash": {r["id"]: r for r in jl(HERE / "clef-flash/outputs.jsonl")},
    "Laya (Router)": {r["id"]: r for r in jl(HERE / "laya-router/outputs.jsonl")},
    "Laya (multilingual, max_len 8192)": {r["id"]: r for r in jl(HERE / "laya-multilingual-8k/outputs.jsonl")},
    "Kev-0.8B": {r["id"]: answers_from_systemone(r["response"]) for r in jl(HERE / "kev/outputs.jsonl")},
}
out = {"holdout_dataset": "singularity-layer/MARC-realworld-holdout-r5@7cb63eb4528f0d520177a025ed23968d870627e5",
       "job": "https://huggingface.co/jobs/ivaavi-ehlabs/6b1504ee5f905d98005f279e", "models": {}}
for name, ans in models.items():
    t = score_typed(rows, ans)
    t.update(split(rows, ans))
    t["rows_fully_right"] = fully_right(rows, ans)
    t["answered_rows"] = sum(1 for r in rows if (ans.get(r["id"]) or {}).get("decision"))
    out["models"][name] = t
(HERE / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
