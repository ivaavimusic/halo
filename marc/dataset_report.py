"""Report on a scenario-generation run: pass rates, label balance, cost, shortcut and neutrality audits."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from marc.llm_clients import PRICES_PER_M

# Brands the founder's own company runs; their pick rate must not exceed their share of candidates.
OWN_BRAND_MARKERS = ("singularity", "x402layer", "eventhorizon", "event horizon")


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []


def _cost(provider: str, model: str, usage: dict[str, Any] | None) -> float:
    if not usage:
        return 0.0
    pin, pout = PRICES_PER_M[(provider, model)]
    return (int(usage.get("prompt_tokens") or 0) * pin + int(usage.get("completion_tokens") or 0) * pout) / 1e6


def _prov(rec: dict[str, Any]) -> dict[str, Any]:
    return rec.get("provenance") or rec


def shortcut_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Share of single picks that are also the cheapest / top-rated / first-listed candidate, vs chance."""
    n = cheap = top = first = 0
    chance = 0.0
    for r in rows:
        d = r["expected_decision"]
        cands = r["request"]["candidates"]
        if d["decision_type"] != "single" or len(cands) < 2:
            continue
        pick = d["selected_services"][0]
        costs = {c["service_id"]: c["pricing"].get("unit_cost_usd") for c in cands if isinstance(c["pricing"].get("unit_cost_usd"), (int, float))}
        ratings = {
            c["service_id"]: max((float(x["score"]) / float(x.get("scale_max") or 5) for x in c["trust"].get("ratings") or [] if isinstance(x.get("score"), (int, float))), default=None)
            for c in cands
        }
        ratings = {k: v for k, v in ratings.items() if v is not None}
        n += 1
        cheap += int(bool(costs) and costs.get(pick) == min(costs.values()))
        top += int(bool(ratings) and ratings.get(pick) == max(ratings.values()))
        first += int(cands[0]["service_id"] == pick)
        chance += 1 / len(cands)
    if not n:
        return {}
    return {"n": n, "cheapest": round(cheap / n, 3), "top_rated": round(top / n, 3), "first": round(first / n, 3), "chance": round(chance / n, 3)}


def neutrality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    shown = picked = slots = picks = 0
    for r in rows:
        cands = r["request"]["candidates"]
        sel = set(r["expected_decision"]["selected_services"])
        for c in cands:
            own = any(m in f"{c['name']} {c['provider']}".lower() for m in OWN_BRAND_MARKERS)
            slots += 1
            shown += own
            if c["service_id"] in sel:
                picks += 1
                picked += own
    return {"own_brand_share_of_candidates": round(shown / max(1, slots), 4), "own_brand_share_of_picks": round(picked / max(1, picks), 4), "own_brand_candidates": shown, "own_brand_picks": picked}


def report(out_dir: Path, split: str) -> dict[str, Any]:
    acc = _load(out_dir / f"{split}.accepted.jsonl")
    rej = _load(out_dir / f"{split}.rejected.jsonl")
    allr = acc + rej
    by_stage = collections.Counter(r.get("stage") for r in rej)
    per_type: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    per_pair: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    spend: dict[str, float] = collections.defaultdict(float)
    for r in allr:
        p = _prov(r)
        st = p["spec"]["scenario_type"]
        pair = f"{p['author']['model']} -> {p['grader']['model']}"
        per_type[st][0] += 1
        per_type[st][1] += int(r["accepted"])
        per_pair[pair][0] += 1
        per_pair[pair][1] += int(r["accepted"])
        for role in ("author", "grader"):
            spend[p[role]["provider"]] += _cost(p[role]["provider"], p[role]["model"], p[role].get("usage"))
        spend[p["author"]["provider"]] += _cost(p["author"]["provider"], p["author"]["model"], p["author"].get("repair_usage"))
    reasons = collections.Counter()
    for r in rej:
        for why in r.get("reasons") or []:
            reasons[why.split(":")[0].split(" svc_")[0][:70]] += 1
    n_acc = max(1, len(acc))
    return {
        "attempted": len(allr),
        "accepted": len(acc),
        "pass_rate": round(len(acc) / max(1, len(allr)), 3),
        "rejected_at_stage": dict(by_stage),
        "top_reject_reasons": reasons.most_common(12),
        "pass_by_scenario_type": {k: f"{v[1]}/{v[0]}" for k, v in sorted(per_type.items())},
        "pass_by_author_grader": {k: f"{v[1]}/{v[0]}" for k, v in per_pair.items()},
        "accepted_after_repair": sum(1 for r in acc if _prov(r).get("repaired")),
        "accepted_decision_types": dict(collections.Counter(r["decision_type"] for r in acc)),
        "accepted_topologies": dict(collections.Counter(r.get("topology") for r in acc if r.get("topology"))),
        "accepted_protocols": dict(collections.Counter(c["protocol"] for r in acc for c in r["request"]["candidates"]).most_common(12)),
        "candidates_per_row": round(sum(len(r["request"]["candidates"]) for r in acc) / n_acc, 2),
        "spend_usd_by_provider": {k: round(v, 4) for k, v in spend.items()},
        "usd_per_1k_accepted_by_provider": {k: round(1000 * v / n_acc, 3) for k, v in spend.items()},
        "shortcut_rates_single": shortcut_rates(acc),
        "neutrality": neutrality(acc),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise a MARC scenario-generation run.")
    parser.add_argument("--out-dir", default="data/marc_llm/pilot")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    print(json.dumps(report(Path(args.out_dir), args.split), indent=2))


if __name__ == "__main__":
    main()
