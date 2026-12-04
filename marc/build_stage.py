"""Quota-driven MARC generation for one split, then a shortcut-balanced final selection.

Each round counts accepted rows per decision type, estimates the pass rate of each type from this run
(falling back to the pilot's rates), and plans just enough specs to close the gap. Spend caps apply to the
whole stage: spend already in the ledger since ``--since`` counts against them, so a restart cannot overspend.

``select`` writes the final file: every non-single row up to its quota, and single rows chosen so the share
that are also the cheapest / top-rated candidate stays near chance (1 / number of candidates).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from marc.dataset_report import shortcut_rates
from marc.llm_clients import SpendCapReached, SpendLedger, set_concurrency
from marc.scenario_gen import PAYMENT_RE, REGION_RE, plan_specs, run_spec, split_pools

# Scenario types that produce each decision, with their sampling weights inside the decision.
TYPES_BY_DECISION = {
    "single": [("tradeoff_single", 1.2), ("nl_critical_single", 1.0), ("conflicting_evidence", 0.9),
               ("missing_evidence", 0.8), ("adversarial_listing", 0.9)],
    "workflow": [("workflow_dag", 1.0)],
    "abstain": [("infeasible_abstain", 0.6), ("workflow_abstain", 0.4)],
    "clarify": [("underspecified_clarify", 1.0)],
}
PILOT_PASS = {"single": 0.68, "workflow": 0.45, "clarify": 0.58, "abstain": 0.42}
# Weights over scenario_gen.PAIRS, set from measured stage-1 cost per accepted row: GLM grades most rows
# (about a third of Mistral's cost per call); Mistral grades ~15% for a third grader family; Baseten's gpt-oss
# endpoint throttles, so it carries a small share.
PAIR_WEIGHTS = [0.50, 0.15, 0.03, 0.03, 0.07, 0.22]
SINGLE_OVERSAMPLE = 1.10  # extra singles so selection can steer the shortcut rates toward chance


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []


def spent_since(ledger_path: Path, since: str) -> dict[str, float]:
    out: dict[str, float] = collections.defaultdict(float)
    for r in load_rows(ledger_path):
        if r["ts"] >= since:
            out[r["provider"]] += r["cost_usd"]
    return dict(out)


def shortcut_flags(row: dict[str, Any]) -> tuple[bool, bool, float]:
    cands = row["request"]["candidates"]
    pick = row["expected_decision"]["selected_services"][0]
    costs = {c["service_id"]: c["pricing"].get("unit_cost_usd") for c in cands if isinstance(c["pricing"].get("unit_cost_usd"), (int, float))}
    ratings = {}
    for c in cands:
        vals = [float(x["score"]) / float(x.get("scale_max") or 5) for x in c["trust"].get("ratings") or [] if isinstance(x.get("score"), (int, float))]
        if vals:
            ratings[c["service_id"]] = max(vals)
    cheap = bool(costs) and costs.get(pick) == min(costs.values())
    top = bool(ratings) and ratings.get(pick) == max(ratings.values())
    return cheap, top, 1.0 / len(cands)


def select_singles(rows: list[dict[str, Any]], k: int, seed: int, must: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Greedily pick ``k`` single rows keeping cheapest- and top-rated-pick rates close to chance.

    ``must`` rows are taken first (up to ``k``) and the greedy fill continues from their shortcut rates."""
    rng = random.Random(seed)
    cells: dict[tuple[bool, bool], list[tuple[float, dict[str, Any]]]] = collections.defaultdict(list)
    for r in rows:
        cheap, top, chance = shortcut_flags(r)
        cells[(cheap, top)].append((chance, r))
    for v in cells.values():
        rng.shuffle(v)
    chosen: list[dict[str, Any]] = list((must or [])[:k])
    flags = [shortcut_flags(r) for r in chosen]
    n_cheap = sum(f[0] for f in flags)
    n_top = sum(f[1] for f in flags)
    chance_sum = sum(f[2] for f in flags)
    while len(chosen) < k and any(cells.values()):
        best, best_score = None, math.inf
        for key, items in cells.items():
            if not items:
                continue
            ch = items[-1][0]
            n = len(chosen) + 1
            c_rate = (n_cheap + key[0]) / n
            t_rate = (n_top + key[1]) / n
            chance = (chance_sum + ch) / n
            score = abs(c_rate - chance) + abs(t_rate - chance)
            if score < best_score:
                best, best_score = key, score
        ch, row = cells[best].pop()
        chosen.append(row)
        n_cheap += best[0]
        n_top += best[1]
        chance_sum += ch
    return chosen


# Theme caps applied at selection: share of a mode's rows that may carry one over-used theme.
THEME_CAPS = {
    "clarify": (lambda r: bool(REGION_RE.search(str(r["expected_decision"]["abstention"].get("clarification_needed") or ""))), 0.25),
    "abstain": (lambda r: bool(PAYMENT_RE.search(r["request"]["intent"] + " " + r["request"]["natural_language_constraints"])), 0.40),
}


def cap_theme(
    rows: list[dict[str, Any]], k: int, is_theme, max_share: float, rng: random.Random, priority: set[str] | None = None
) -> list[dict[str, Any]]:
    """Pick up to ``k`` rows with at most ``max_share`` of them matching ``is_theme`` (other rows first).

    Rows whose id is in ``priority`` come first within each group."""
    themed = [r for r in rows if is_theme(r)]
    other = [r for r in rows if not is_theme(r)]
    rng.shuffle(themed)
    rng.shuffle(other)
    if priority:
        themed.sort(key=lambda r: r["id"] not in priority)
        other.sort(key=lambda r: r["id"] not in priority)
    n_other = min(len(other), k)
    n_themed = min(len(themed), k - n_other, math.floor(max_share * n_other / (1 - max_share)) if max_share < 1 else k)
    return other[:n_other] + themed[:n_themed]


def run_round(specs, ledger, seed, workers, acc_path, rej_path) -> tuple[int, int, str]:
    acc_n = rej_n = 0
    stopped = ""
    with ThreadPoolExecutor(max_workers=workers) as pool, acc_path.open("a", encoding="utf-8") as acc, rej_path.open("a", encoding="utf-8") as rej:
        futs = [pool.submit(run_spec, s, ledger, seed) for s in specs]
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except SpendCapReached as exc:
                stopped = str(exc)
                for f in futs:
                    f.cancel()
                continue
            except Exception as exc:  # one malformed row must never lose the rest of the run
                rec = {"accepted": False, "stage": "crash", "reasons": [f"{type(exc).__name__}: {exc}"[:300]]}
            fh = acc if rec["accepted"] else rej
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if rec["accepted"]:
                acc_n += 1
            else:
                rej_n += 1
    return acc_n, rej_n, stopped


def generate(args: argparse.Namespace) -> None:
    catalog = [json.loads(line) for line in Path(args.catalog).open(encoding="utf-8") if line.strip()]
    pools = split_pools(catalog)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    acc_path, rej_path = out / f"{args.split}.accepted.jsonl", out / f"{args.split}.rejected.jsonl"
    state_path = out / f"{args.split}.state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"next_idx": args.idx_start, "round": 0}
    targets = {"single": round(args.n * args.mix[0] * SINGLE_OVERSAMPLE), "workflow": round(args.n * args.mix[1]),
               "abstain": round(args.n * args.mix[2]), "clarify": round(args.n * args.mix[3])}
    if args.targets:
        targets = {k: int(v) for k, v in (kv.split("=") for kv in args.targets.split(","))}
    caps = {"nebius": args.cap_nebius, "baseten": args.cap_baseten, "mistral": args.cap_mistral}
    ledger = SpendLedger(Path(args.ledger), caps_usd=caps, spent_usd=spent_since(Path(args.ledger), args.since), since=args.since)
    print(json.dumps({"targets": targets, "caps": caps, "spent_at_start": ledger.summary()}))

    for _ in range(args.max_rounds):
        acc = load_rows(acc_path)
        rej = load_rows(rej_path)
        have = collections.Counter(r["decision_type"] for r in acc)
        tried = collections.Counter((r.get("provenance") or r).get("spec", {}).get("target") for r in acc + rej)
        rng = random.Random(args.seed + state["round"])
        need: dict[str, int] = {}
        for dec, tgt in targets.items():
            gap = tgt - have.get(dec, 0)
            if gap <= 0:
                continue
            rate = (have.get(dec, 0) + 2 * PILOT_PASS[dec]) / (tried.get(dec, 0) + 2) if tried.get(dec) else PILOT_PASS[dec]
            need[dec] = math.ceil(gap / max(0.15, rate) * 1.05)
        if not need:
            break
        # Scale every decision's spec count by the same factor so a round never starves a decision type.
        scale = min(1.0, args.round_size / sum(need.values()))
        types: list[str] = []
        for dec, k in need.items():
            names, w = zip(*TYPES_BY_DECISION[dec], strict=True)
            types += rng.choices(names, w, k=max(1, round(k * scale)))
        rng.shuffle(types)
        specs = plan_specs(pools, len(types), args.split, args.seed * 1000 + state["round"], types=types,
                           pair_weights=PAIR_WEIGHTS, idx_base=state["next_idx"], evidence_only=args.evidence_rich)
        state["next_idx"] += len(types)
        state["round"] += 1
        state_path.write_text(json.dumps(state))
        a, r, stopped = run_round(specs, ledger, args.seed, args.workers, acc_path, rej_path)
        print(json.dumps({"round": state["round"], "specs": len(types), "accepted": a, "rejected": r,
                          "have": dict(collections.Counter(x["decision_type"] for x in load_rows(acc_path))),
                          "spend": ledger.summary()}), flush=True)
        if stopped:
            print(json.dumps({"stopped": stopped}))
            break


def select(args: argparse.Namespace) -> None:
    acc = []
    for d in args.pool_dirs or [args.out_dir]:
        acc += load_rows(Path(d) / f"{args.split}.accepted.jsonl")
    priority: set[str] = set()
    for d in args.priority_dirs or []:
        priority |= {r["id"] for r in load_rows(Path(d) / f"{args.split}.accepted.jsonl")}
    by = collections.defaultdict(list)
    for r in acc:
        by[r["decision_type"]].append(r)
    rng = random.Random(args.seed)
    final = []
    for dec, share in zip(("workflow", "abstain", "clarify"), args.mix[1:], strict=True):
        k = round(args.n * share)
        if dec in THEME_CAPS:
            is_theme, cap = THEME_CAPS[dec]
            final += cap_theme(by[dec], k, is_theme, cap, rng, priority)
        else:
            rows = by[dec][:]
            rng.shuffle(rows)
            rows.sort(key=lambda r: r["id"] not in priority)
            final += rows[:k]
    # Singles fill the rest, never above their share, and are chosen against the shortcut audit.
    # Never above the single share of the ACTUAL final set, even when another mode fell short of its quota.
    cap_by_share = math.floor(len(final) * args.mix[0] / (1 - args.mix[0]))
    n_single = min(round(args.n * args.mix[0]), len(by["single"]), max(0, args.n - len(final)), cap_by_share)
    must = [r for r in by["single"] if r["id"] in priority]
    rest = [r for r in by["single"] if r["id"] not in priority]
    final += select_singles(rest, n_single, args.seed, must=must)
    rng.shuffle(final)
    path = Path(args.out_dir) / f"{args.split}.final.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    mix = collections.Counter(r["decision_type"] for r in final)
    themes = {dec: round(sum(fn(r) for r in final if r["decision_type"] == dec) / max(1, mix.get(dec, 0)), 3) for dec, (fn, _) in THEME_CAPS.items()}
    print(json.dumps({"rows": len(final), "mix": {k: f"{v} ({v / max(1, len(final)):.1%})" for k, v in mix.items()},
                      "theme_shares": {"clarify_region": themes["clarify"], "abstain_payment": themes["abstain"]},
                      "shortcuts_single": shortcut_rates(final), "path": str(path)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Quota-driven MARC generation and balanced selection.")
    parser.add_argument("command", choices=["generate", "select"])
    parser.add_argument("--split", choices=["train", "eval_unseen"], required=True)
    parser.add_argument("--n", type=int, required=True, help="final rows wanted")
    parser.add_argument("--mix", type=float, nargs=4, default=[0.50, 0.20, 0.15, 0.15], metavar=("SINGLE", "WORKFLOW", "ABSTAIN", "CLARIFY"))
    parser.add_argument("--catalog", default="data/catalog/enriched_catalog.jsonl")
    parser.add_argument("--out-dir", default="data/marc_llm/stage1")
    parser.add_argument("--ledger", default="data/spend/ledger.jsonl")
    parser.add_argument("--since", default="", help="ISO time; ledger spend since then counts against the caps")
    parser.add_argument("--cap-nebius", type=float, default=0.0)
    parser.add_argument("--cap-baseten", type=float, default=0.0)
    parser.add_argument("--cap-mistral", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--round-size", type=int, default=400)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--idx-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--targets", default="", help="absolute accepted-row targets, e.g. single=2100,workflow=840")
    parser.add_argument("--evidence-rich", action="store_true", help="v8: evidence-only seeds and feedback-rich rows")
    parser.add_argument("--priority-dirs", nargs="*", default=None, help="select: rows from these pools are taken first")
    parser.add_argument("--pool-dirs", nargs="*", default=None, help="select: accepted pools to combine (default --out-dir)")
    parser.add_argument("--concurrency", default="", help="per-provider limits for this process, e.g. baseten=3,nebius=8")
    args = parser.parse_args()
    if args.concurrency:
        set_concurrency({k: int(v) for k, v in (kv.split("=") for kv in args.concurrency.split(","))})
    if args.command == "generate":
        if not args.since:
            parser.error("--since is required for generate (stage start time)")
        generate(args)
    else:
        select(args)


if __name__ == "__main__":
    main()
