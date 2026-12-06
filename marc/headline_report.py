"""Headline same-rows comparison: MARC round 3 against every hosted model, each on exactly the rows that model saw.

Scored from saved outputs only ($0, no GPU, no API): MARC's seed-0 eval outputs on MARC-eval-unseen are cut to the
150-row frontier sample, to GPT-6.1-Terra's own 120-row sample, and kept whole for the 1,000-row comparison with
Qwen3.8-27B. Every generative answer goes through the same parser and scorers (``marc.model_scoring.score`` for exact
match and hard-constraint violations, ``marc.typed_decisions`` for typed accuracy).

    python3 -m marc.headline_report \
        --eval-rows <MARC-eval-unseen 1,000 rows .jsonl> --main150 <main150_s0.jsonl> --sample120 <sample120.jsonl> \
        --marc <round3 trained_hint_s0.outputs.jsonl> --gpt <gpt-6.1-terra-s120 dir> --qwen <qwen3.8-27b dir> \
        --out marc/reports/frontier/headline.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.model_scoring import score
from marc.typed_decisions import answers_from_generation, score_typed

RUNS = Path(__file__).parent / "reports" / "frontier" / "runs"
FRONTIER_150 = {
    "Gemini 3.8 Flash": "gemini-flash",
    "Claude Sonnet 5.5": "sonnet",
    "Mistral Large 4": "mistral-large",
    "DeepSeek V4 Pro 0813": "deepseek",
    "Claude Haiku 5.5": "haiku",
}
MARC_USD_PER_1K, MARC_P50_S = 0.042, 0.46  # card hardware table: one H200 on HF Jobs; vLLM, one request at a time


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _texts(p: Path) -> dict[str, str]:
    return {r["id"]: r.get("text", "") for r in _rows(p)}


def _metrics(rows: list[dict], texts: dict[str, str]) -> dict:
    m = score(rows, texts)
    t = score_typed(rows, {r["id"]: answers_from_generation(texts.get(r["id"], "")) for r in rows})
    return {
        "rows": len(rows),
        "typed_accuracy": t["typed_accuracy"],
        "decision_mode_accuracy": t["decision_mode_accuracy"],
        "single_pick_accuracy": t["single_pick_accuracy"],
        "exact_match": m["exact_match"],
        "hard_violation_rate": m["hard_violation_rate"],
        "valid_json_rate": m["valid_json_rate"],
    }


def _api(d: Path, rows: list[dict]) -> dict:
    rep = json.loads((d / "report.json").read_text())
    texts = _texts(d / "outputs.jsonl")
    assert set(texts) >= {r["id"] for r in rows}, f"{d}: outputs miss some rows"
    usd = sum(v.get("usd", 0.0) if isinstance(v, dict) else v for v in rep["spend"].values())
    return _metrics(rows, texts) | {
        "model_route": rep["model"],
        "usd_per_1k_decisions": round(usd / len(rows) * 1000, 3),
        "latency_p50_s": round(rep["latency_p50_s"], 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--eval-rows", "--main150", "--sample120", "--marc", "--gpt", "--qwen", "--out"):
        ap.add_argument(a, type=Path, required=True)
    a = ap.parse_args()
    full, m150, s120 = _rows(a.eval_rows), _rows(a.main150), _rows(a.sample120)
    by_id = {r["id"]: r for r in full}
    for r in m150 + s120:  # the samples must be the same rows, with the same gold, as the full eval
        assert by_id[r["id"]]["expected_decision_json"] == r["expected_decision_json"], r["id"]
    marc = _texts(a.marc)
    assert set(marc) >= set(by_id), "MARC outputs miss eval rows"
    marc_extra = {"usd_per_1k_decisions": MARC_USD_PER_1K, "latency_p50_s": MARC_P50_S}

    out: dict = {
        "how": "same rows per comparison, same prompt (schema hint), same parser and scorers, temperature 0; "
        "rescored from saved outputs with marc.headline_report, $0",
        "marc_outputs": "round 3 (Hub main ec819b0a) seed-0 eval outputs, round3/eval/trained_hint_s0.outputs.jsonl",
        "cost_note": "MARC: one H200 on Hugging Face Jobs at 32.8 decisions/s batched. Hosted models: API spend on "
        "these rows / rows x 1,000. Latency: median seconds per decision, one request at a time; hosted models "
        "include the network.",
        "main150": {"rows": "150-row seed-0 stratified sample (75 single / 30 workflow / 23 abstain / 22 clarify), "
                    "ids in marc/reports/frontier/main150_s0_ids.txt",
                    "MARC-0.8B": _metrics(m150, marc) | marc_extra},
        "gpt120": {"rows": "GPT-6.1-Terra's own 120-row seed-0 stratified sample (60/24/18/18), registry "
                   "openrouter-gpt-6.1-terra-s120",
                   "MARC-0.8B": _metrics(s120, marc) | marc_extra,
                   "GPT-6.1-Terra": _api(a.gpt, s120)},
        "full1000": {"rows": "all 1,000 rows of MARC-eval-unseen",
                     "MARC-0.8B": _metrics(full, marc) | marc_extra,
                     "Qwen3.8-27B": _api(a.qwen, full)},
    }
    for name, d in FRONTIER_150.items():
        out["main150"][name] = _api(RUNS / d / "main", m150)
    out["main150"]["Qwen3.8-27B"] = _metrics(m150, _texts(a.qwen / "outputs.jsonl")) | {
        "note": "cut from its 1,000-row run"}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for k in ("main150", "gpt120", "full1000"):
        print(f"## {k}")
        for name, v in out[k].items():
            if isinstance(v, dict):
                print(f"{name:22s} typed {v['typed_accuracy']:.3f}  EM {v['exact_match']:.3f}  "
                      f"viol {v['hard_violation_rate']:.3f}  $/1k {v.get('usd_per_1k_decisions', '')}  "
                      f"p50 {v.get('latency_p50_s', '')}")


if __name__ == "__main__":
    main()
