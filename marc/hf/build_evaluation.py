"""Build marc/hf/EVALUATION.json: every number on the model card, with the report file it comes from.

Reads only saved reports under marc/reports/ (no model or API calls). Run from the repo root:
    python3 marc/hf/build_evaluation.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "marc" / "reports"
OUT = Path(__file__).resolve().parent / "EVALUATION.json"


def load(rel: str) -> dict:
    return json.loads((REP / rel).read_text())


def src(rel: str) -> str:
    return f"marc/reports/{rel}"


FRONTIER = {
    "Claude Opus 5.5": "opus", "Claude Sonnet 5.5": "sonnet", "Claude Haiku 5.5": "haiku",
    "Gemini 4 Argon": "gemini-pro", "Gemini 3.8 Flash": "gemini-flash", "Grok 4.7": "grok",
    "Mistral Large 4": "mistral-large", "DeepSeek V4 Pro 0813": "deepseek", "Qwen3.8 Max 0902": "qwen-max",
    "GLM-5.4": "glm",
}
TYPED_BASELINES = {
    "Jev 1.14": "round1/baseline_jev.json", "Laya (Router)": "round1/baseline_laya-router.json",
    "Laya (multilingual-8k)": "round1/baseline_laya-multilingual-8k.json", "Kev-0.8B": "round1/baseline_kev.json",
    "Singularity-xMESH-0.8B": "round1/baseline_xmesh.json", "Cloudflare clef-flash": "round1/baseline_clef-flash.json",
    "Qwen3.8-27B (Nebius)": "round1/baseline_qwen3.8-27b.json",
    "GPT-6.1-Terra (OpenRouter, 120-row sample)": "round1/baseline_gpt-6.1-terra_sample120.json",
}
BENCH = {
    "MARC-0.8B round 3": "typed_decisions/marc-r3.json", "MARC-0.8B round 1": "typed_decisions/marc-r1.json",
    "Jev 1.14": "typed_decisions/jev.json", "Laya (Router)": "typed_decisions/laya.json",
    "Kev-0.8B": "typed_decisions/kev.json", "Singularity-xMESH-0.8B": "typed_decisions/xmesh.json",
    "Cloudflare clef-flash": "typed_decisions/clef-flash.json", "Qwen3.5-0.8B base": "typed_decisions/base.json",
}


def main() -> None:
    r3 = load("round3/trained_hint_s0.json")
    base = load("round1/base_hint_s0.json")
    ev = {
        "model": "singularity-layer/Singularity-MARC-0.8B",
        "revision": "ec819b0ac1deeed535f3aa8f929b0c29d8c12c6f",
        "round": 3,
        "base_model": "Qwen/Qwen3.5-0.8B",
        "notes": [
            "All numbers produced by our harness unless 'published'. Same request payload and scorer for every model.",
            "Typed accuracy = decision mode right, and for a single pick the right service.",
            "Latency is not like-for-like: local decision models ran one request at a time on an H200, MARC and the "
            "base in vLLM, hosted models include the network.",
        ],
    }

    ev["marc_eval_unseen"] = {
        "dataset": "singularity-layer/MARC-eval-unseen (1,000 rows, every candidate brand unseen in training)",
        "MARC-0.8B round 3": {"source": src("round3/trained_hint_s0.json"), "full_decisions": r3["marc"],
                              "typed": r3["typed"], "permutation": r3["permutation"],
                              "batched_seconds_per_row": r3["batched_seconds_per_row"]},
        "Qwen3.5-0.8B base": {"source": src("round1/base_hint_s0.json"), "full_decisions": base["marc"],
                              "typed": base["typed"], "permutation": base.get("permutation"),
                              "batched_seconds_per_row": base.get("batched_seconds_per_row")},
    }
    for name, rel in TYPED_BASELINES.items():
        d = load(rel)
        ev["marc_eval_unseen"][name] = {"source": src(rel), "typed": d["typed"],
                                        "full_decisions": d.get("marc"),
                                        "latency_p50_s": d.get("latency_p50_s"), "latency_p95_s": d.get("latency_p95_s"),
                                        "usd_per_call": d.get("usd_per_call")}
    ev["marc_eval_unseen"]["Jev 1.14"]["usd_per_call"] = 0.00016
    ev["marc_eval_unseen"]["Jev 1.14"]["usd_per_call_source"] = "TypeSafe billing for the run, as on the model card"

    m150 = {"rows": "150-row stratified sample, ids in marc/reports/frontier/main150_s0_ids.txt",
            "MARC-0.8B round 3": {"source": src("frontier/marc_r3_main150_typed.json") + " and "
                                  + src("frontier/summary.json"),
                                  "typed": load("frontier/marc_r3_main150_typed.json")["typed"],
                                  "exact_match": load("frontier/summary.json")["MARC r3"]["main150_em"]}}
    for name, d in FRONTIER.items():
        p = REP / f"frontier/runs/{d}/main/report.json"
        if p.exists():
            x = json.loads(p.read_text())
            m150[name] = {"source": src(f"frontier/runs/{d}/main/report.json"), "full_decisions": x["marc"],
                          "typed": x["typed"], "latency_p50_s": x["latency_p50_s"], "usd_per_call": x.get("usd_per_call")}
    ev["marc_eval_unseen_frontier_sample"] = m150
    hl = load("frontier/headline.json")
    ev["headline_same_rows"] = {"source": src("frontier/headline.json") + " (marc/headline_report.py)", **hl}

    jv = load("realworld_v2/jev/jev_vs_r3.json")["holdout_r5_49"]
    ho = {"rows": "49 fresh real posts (Ask HN, Software Recommendations SE), collected after round 3, two-labeler key, "
                  "28 single / 19 abstain / 1 clarify / 1 workflow; never used to choose a model",
          "MARC-0.8B round 3": {"source": src("realworld_v2/jev/jev_vs_r3.json"), **jv["MARC r3 (projected)"],
                                "exact_match_full_decision": load("frontier/summary.json")["MARC r3"]["holdout_em"]},
          "Jev 1.14": {"source": src("realworld_v2/jev/jev_vs_r3.json"), **jv["Jev 1.14"],
                       "latency_p50_s": load("realworld_v2/jev/holdout/report.json")["latency_p50_s"]},
          "MARC-0.8B round 1": {"source": src("round5/holdout/r1.json"), "exact_match": 0.327},
          "not run": ["Claude Opus 5.5", "GPT-6.1-Terra"]}
    small = load("holdout_r5/summary.json")
    runtimes = {"Laya (Router)": "pip laya 0.5.12, Router default", "Kev-0.8B": "kev.serve 0588f85f, kev-0.8b bf75a6a8",
                "Singularity-xMESH-0.8B": "own joint_schema_model.py, max_length 8192",
                "Cloudflare clef-flash": "own joint_schema_model.py, max_length 16384",
                "Qwen3.5-0.8B base": "marc.eval_model vLLM, schema hint (as MARC)"}
    for name, runtime in runtimes.items():
        ho[name] = {"source": src("holdout_r5/summary.json"), "job": small["job"], "runtime": runtime,
                    **small["models"][name]}
    for name, d in FRONTIER.items():
        p = REP / f"frontier/runs/{d}/ho/report.json"
        if p.exists():
            x = json.loads(p.read_text())
            ho[name] = {"source": src(f"frontier/runs/{d}/ho/report.json"), "typed": x["typed"],
                        "exact_match": x["marc"]["exact_match"], "latency_p50_s": x["latency_p50_s"],
                        "usd_per_call": x.get("usd_per_call")}
    ev["real_questions_holdout_49"] = ho

    v2 = load("realworld_v2/report_v2.json")["table"]
    ev["real_questions_53_v2_key"] = {
        "status": "kept for the record, not used for comparisons: its key started from DeepSeek labels, and DeepSeek "
                  "also wrote round 7's training data",
        "source": src("realworld_v2/report_v2.json") + ", " + src("realworld_v2/jev/jev_vs_r3.json") + ", "
                  + src("frontier/summary.json"),
        "MARC-0.8B round 3": v2["MARC r3"]["v2_exact"], "MARC-0.8B round 1": v2["MARC r1"]["v2_exact"],
        "Jev 1.14 (mode + pick)": load("realworld_v2/jev/jev_vs_r3.json")["realworld_v2_53"]["Jev 1.14"]["v2_key_typed"]["v2_mode_plus_pick"],
        "Singularity-xMESH-0.8B (mode + pick)": v2["xMESH"]["v2_exact"],
        "Qwen3.5-0.8B base": v2["Qwen3.5-0.8B base"]["v2_exact"],
        "GPT-6.1-Terra": v2["GPT-6.1-Terra"]["v2_exact"],
        **{k: v["rw_v2_em"] for k, v in load("frontier/summary.json").items() if k not in ("MARC r3", "MARC r6")},
    }

    lb = {"dataset": "LocalLLaMA/typed-decisions@93e940ed20f3671d74b4bdc15e49050355fa397a all/test (400 cases, 2,000 decisions)",
          "Laya typed-decisions (published)": {"accuracy": 0.766, "trained_on_train_split": True, "source": "published"}}
    for name, rel in BENCH.items():
        d = load(rel)
        lb[name] = {"source": src(rel), "accuracy": d["accuracy"], "kl_from_gold": d["kl_from_gold"],
                    "brier": d["brier"], "ece": d["ece"], "trained_on_train_split": name == "MARC-0.8B round 3"}
    lb["published_reference"] = {"Jev 1.13": 0.727, "Laya": 0.362}
    ev["typed_decisions_benchmark"] = lb

    ev["general"] = {
        "source": src("round3/trained_hint_s{0,1,2}.json") + ", " + src("round1/base_hint_s{0,1,2}.json"),
        "MARC-0.8B round 3": {"arc_challenge": 0.6672, "mmlu_samples_seed_0_1_2": [0.466, 0.534, 0.429], "mmlu_mean": 0.4763},
        "Qwen3.5-0.8B base": {"arc_challenge": 0.6203, "mmlu_samples_seed_0_1_2": [0.454, 0.481, 0.442], "mmlu_mean": 0.459},
    }
    ev["calibration"] = {
        "source": src("round3/trained_hint_s0.json"),
        "MARC-0.8B round 3": {k: r3["marc"][k] for k in ("ece", "brier", "confidence_auroc", "token_ece",
                                                         "token_brier", "token_confidence_auroc")},
        "Qwen3.5-0.8B base": {"source": src("round1/token_confidence/base_hint_s0.json"),
                              **{k: v for k, v in load("round1/token_confidence/base_hint_s0.json")["marc"].items()
                                 if "ece" in k or "auroc" in k}},
    }
    speed = {}
    for f in sorted((REP / "speed").glob("*.json")):
        d = json.loads(f.read_text())
        speed[f.stem] = {"source": src(f"speed/{f.name}"), **{k: d.get(k) for k in (
            "runtime", "dtype", "p50_s", "p95_s", "batched_decisions_per_s", "peak_memory_gb", "usd_per_1k_decisions",
            "exact_match", "hourly_usd", "date")}}
    speed["cpu-8vcpu"] = {"runtime": "transformers, fp32", "note": "over 2 minutes per decision; did not finish 100 rows in "
                          "232 minutes", "source": "marc/runs/registry.jsonl"}
    speed["llama.cpp"] = {"status": "not verified: converted GGUF stops on a state-shape assertion at load (b9430)"}
    ev["speed"] = speed
    OUT.write_text(json.dumps(ev, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
