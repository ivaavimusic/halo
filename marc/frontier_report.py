"""Frontier comparison: hosted models vs MARC on real-world v2 (53), the fresh holdout (49) and a 150-row seed-0
stratified sample of MARC-eval-unseen, all scored from saved outputs with the same parser.

    python3 -m marc.frontier_report --rows-dir <dir with rw53.jsonl, holdout49.jsonl, main150_s0.jsonl> \
        --api "Claude Opus 5.5=<runs>/opus" ... \
        --marc "MARC r3=<main outputs>,<rw outputs>,<holdout outputs>" --out marc/reports/frontier/summary.json

An ``--api`` dir holds ``rw/``, ``ho/`` and ``main/`` (each ``outputs.jsonl`` + ``report.json`` from
``marc.api_baseline``); a missing set is left blank. Spend is read from each ``report.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from marc.model_scoring import parse_decision, score
from marc.realworld_v2_report import summarise

KEY = Path(__file__).parent / "reports" / "realworld_v2" / "key_v2.json"


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _texts(p: Path) -> dict[str, str]:
    return {r["id"]: r.get("text", "") for r in _rows(p)} if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", type=Path, required=True)
    ap.add_argument("--api", action="append", default=[])
    ap.add_argument("--marc", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rw, ho, main_rows = (_rows(a.rows_dir / f) for f in ("rw53.jsonl", "holdout49.jsonl", "main150_s0.jsonl"))
    keys = json.loads(KEY.read_text())
    gold = {r["id"]: json.loads(r["expected_decision_json"]) for r in rw}
    for k in keys:
        k["v1_ids"] = gold[k["id"]].get("selected_services") or []

    def row(texts_main, texts_rw, texts_ho, usd=None, errors=None):
        out = {}
        if texts_main:
            m = score(main_rows, texts_main)
            out |= {"main150_em": m["exact_match"], "main150_single": m["exact_match_single"],
                    "main150_abstain_recall": m["abstain_recall"]}
        if texts_rw:
            ans = {}
            for k in keys:
                p = parse_decision(texts_rw.get(k["id"], "")) or {}
                ans[k["id"]] = (p.get("decision_type"), list(p.get("selected_services") or []))
            s = summarise(keys, ans)
            s.pop("_right")
            out |= {"rw_v2_em": s["v2_exact"], "rw_v2_right": s["v2_right"],
                    "rw_v2_false_picks": s["picked_when_only_abstain_fits"],
                    "rw_v2_give_ups": s["gave_up_when_a_pick_is_required"]}
        if texts_ho:
            out["holdout_em"] = score(ho, texts_ho)["exact_match"]
        if usd is not None:
            out["usd"] = round(usd, 4)
        if errors:
            out["errors"] = errors
        return out

    table = {}
    for spec in a.marc:
        name, paths = spec.split("=", 1)
        pm, pr, ph = (Path(x) for x in paths.split(","))
        table[name] = row(_texts(pm), _texts(pr), _texts(ph))
    for spec in a.api:
        name, d = spec.split("=", 1)
        d = Path(d)
        texts, usd, errs = {}, 0.0, {}
        for s in ("main", "rw", "ho"):
            texts[s] = _texts(d / s / "outputs.jsonl")
            if (d / s / "report.json").exists():
                rep = json.loads((d / s / "report.json").read_text())
                usd += sum(v.get("usd", 0.0) if isinstance(v, dict) else v for v in rep["spend"].values())
                if rep["errors"]:
                    errs[s] = rep["errors"]
        table[name] = row(texts["main"], texts["rw"], texts["ho"], usd, errs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(table, indent=1))
    cols = ["main150_em", "rw_v2_em", "rw_v2_false_picks", "rw_v2_give_ups", "holdout_em", "usd", "errors"]
    print("| model | " + " | ".join(cols) + " |")
    for n, r in table.items():
        print(f"| {n} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
