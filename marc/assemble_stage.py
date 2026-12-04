"""Assemble a stage's release files and check the founder's gates.

Inputs: the shortcut-balanced ``<split>.final.jsonl`` files from ``build_stage select``, the warm-up and
general-instruction sets. Outputs ``train.jsonl`` (MARC + warm-up + general, shuffled) and
``eval_unseen.jsonl`` with exact and near duplicates against the eval removed from every training source,
then prints the gate checks and 5 sample rows per decision mode.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

from marc.build_stage import load_rows
from marc.dataset_report import neutrality, shortcut_rates
from marc.dedup import find_duplicates
from marc.scenario_gen import PAYMENT_RE, REGION_RE

MODES = ("single", "workflow", "abstain", "clarify")


def pass_rate(out_dir: Path, split: str) -> tuple[int, int]:
    acc = load_rows(out_dir / f"{split}.accepted.jsonl")
    rej = load_rows(out_dir / f"{split}.rejected.jsonl")
    return len(acc), len(acc) + len(rej)


def theme_shares(train: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Share of rows carrying an over-used theme (stage 1 review): region clarify, payment rules."""
    out = {}
    for name, rows in (("train", train), ("eval", eval_rows)):
        for dec in ("clarify", "abstain", "single", "workflow"):
            sub = [r for r in rows if r["decision_type"] == dec]
            if not sub:
                continue
            if dec == "clarify":
                hit = sum(bool(REGION_RE.search(str(r["expected_decision"]["abstention"].get("clarification_needed") or ""))) for r in sub)
                out[f"{name}_clarify_region"] = round(hit / len(sub), 3)
            else:
                hit = sum(bool(PAYMENT_RE.search(r["request"]["intent"] + " " + r["request"]["natural_language_constraints"])) for r in sub)
                out[f"{name}_{dec}_payment"] = round(hit / len(sub), 3)
    return out


def gates(train: list[dict[str, Any]], acc: int, tried: int, n_near: int, n_exact: int) -> dict[str, Any]:
    n = max(1, len(train))
    mix = collections.Counter(r["decision_type"] for r in train)
    share = {m: mix.get(m, 0) / n for m in MODES}
    sc = shortcut_rates(train)
    checks = {
        "single <= 50%": share["single"] <= 0.50 + 1e-9,
        "workflow >= 15%": share["workflow"] >= 0.15,
        "abstain >= 12%": share["abstain"] >= 0.12,
        "clarify >= 12%": share["clarify"] >= 0.12,
        "cheapest within 0.1 of chance": abs(sc.get("cheapest", 0) - sc.get("chance", 0)) <= 0.1,
        "top-rated within 0.1 of chance": abs(sc.get("top_rated", 0) - sc.get("chance", 0)) <= 0.1,
        "first-listed within 0.1 of chance": abs(sc.get("first", 0) - sc.get("chance", 0)) <= 0.1,
        "pass rate >= 45%": acc / max(1, tried) >= 0.45,
        "zero train/eval duplicates": n_near == 0 and n_exact == 0,
    }
    return {"share": {k: round(v, 3) for k, v in share.items()}, "shortcuts": sc, "pass_rate": round(acc / max(1, tried), 3),
            "accepted": acc, "attempted": tried, "checks": checks, "all_pass": all(checks.values())}


def drop_dups(rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], threshold: float) -> tuple[list[dict[str, Any]], int]:
    res = find_duplicates(rows, eval_rows, threshold)
    bad = {a for a, *_ in res["near"]} | {a for a, _ in res["exact"]}
    return [r for r in rows if r["id"] not in bad], len(bad)


def sample_rows(rows: list[dict[str, Any]], k: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out = {}
    for m in MODES:
        pool = [r for r in rows if r["decision_type"] == m]
        out[m] = rng.sample(pool, min(k, len(pool)))
    return out


def describe(r: dict[str, Any]) -> str:
    req, d = r["request"], r["expected_decision"]
    names = {c["service_id"]: c["name"] for c in req["candidates"]}
    head = f"[{r['scenario_type']} | {r['provenance']['author']['model'].split('/')[-1]} -> {r['provenance']['grader']['model'].split('/')[-1]}]"
    lines = [head, f"  intent: {req['intent'][:220]}"]
    if req.get("natural_language_constraints"):
        lines.append(f"  nl: {req['natural_language_constraints'][:200]}")
    if d["workflow_steps"]:
        by = {s["step_id"]: names.get(s["service_id"], s["service_id"]) for s in d["workflow_steps"]}
        lines.append("  dag: " + "; ".join(f"{by[s['step_id']]} <- {[by.get(x, x) for x in s['depends_on']]}" for s in d["workflow_steps"]))
    elif d["decision_type"] == "clarify":
        lines.append(f"  asks: {d['abstention'].get('clarification_needed')}")
    else:
        lines.append(f"  answer: {d['decision_type']} {[names.get(x, x) for x in d['selected_services']]}")
    lines.append(f"  why: {d.get('rationale', '')[:240]}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble stage release files and check gates.")
    parser.add_argument("--gen-dir", default="data/marc_llm/stage1")
    parser.add_argument("--warmup", default="data/aux/warmup_atd.jsonl")
    parser.add_argument("--general", default="data/aux/general_oasst2.jsonl")
    parser.add_argument("--general-share", type=float, default=0.12, help="share of the final train file")
    parser.add_argument("--out-dir", default="data/marc_release/stage1")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--exclude", default="marc/reports/excluded_rows.json", help="JSON {row_id: reason} removed from every split")
    parser.add_argument("--rate-dirs", nargs="*", default=None, help="generation dirs whose accepted/rejected rows give the pass rate")
    args = parser.parse_args()

    gen = Path(args.gen_dir)
    excluded = json.loads(Path(args.exclude).read_text()) if args.exclude and Path(args.exclude).exists() else {}
    marc_train = [r for r in load_rows(gen / "train.final.jsonl") if r["id"] not in excluded]
    eval_rows = [r for r in load_rows(gen / "eval_unseen.final.jsonl") if r["id"] not in excluded]
    warm = load_rows(Path(args.warmup))
    general_pool = load_rows(Path(args.general))

    raw = find_duplicates(marc_train, eval_rows, args.threshold)
    marc_train, dropped_marc = drop_dups(marc_train, eval_rows, args.threshold)
    warm, dropped_warm = drop_dups(warm, eval_rows, args.threshold)
    n_general = round(args.general_share * (len(marc_train) + len(warm)) / (1 - args.general_share))
    general, dropped_gen = drop_dups(general_pool[:n_general], eval_rows, args.threshold)
    within = find_duplicates(marc_train, None, args.threshold)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = marc_train + warm + general
    random.Random(args.seed).shuffle(train)
    with (out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for r in train:
            fh.write(json.dumps({**r, "kind": r.get("kind", "marc")}, ensure_ascii=False) + "\n")
    with (out / "eval_unseen.jsonl").open("w", encoding="utf-8") as fh:
        for r in eval_rows:
            fh.write(json.dumps({**r, "kind": "marc"}, ensure_ascii=False) + "\n")

    acc, tried = 0, 0
    for d in args.rate_dirs or [args.gen_dir]:
        for split in ("train", "eval_unseen"):
            a, t = pass_rate(Path(d), split)
            acc, tried = acc + a, tried + t
    report = {
        "train_rows": {"marc": len(marc_train), "warmup": len(warm), "general": len(general), "total": len(train)},
        "eval_rows": len(eval_rows),
        "excluded_rows": len(excluded),
        "eval_mix": dict(collections.Counter(r["decision_type"] for r in eval_rows)),
        "eval_shortcuts": shortcut_rates(eval_rows),
        "dedup": {"marc_train_vs_eval_before_removal": {"near": len(raw["near"]), "exact": len(raw["exact"])},
                  "removed": {"marc": dropped_marc, "warmup": dropped_warm, "general": dropped_gen},
                  "within_marc_train_near": len(within["near"]), "within_marc_train_exact": len(within["exact"])},
        "neutrality_train": neutrality(marc_train),
        "theme_shares": theme_shares(marc_train, eval_rows),
        "gates": gates(marc_train, acc, tried, len(raw["near"]), len(raw["exact"])),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    for m, rows in sample_rows(marc_train, 5, args.seed).items():
        print(f"\n===== {m} =====")
        for r in rows:
            print(describe(r))


if __name__ == "__main__":
    main()
