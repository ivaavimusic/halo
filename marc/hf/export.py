"""Export the MARC release files to HuggingFace-ready JSONL with one flat schema.

Every row keeps ``messages`` (what SFT trains on) as a list of {role, content} strings; nested structures whose value
types vary between rows (constraint values, evidence) are stored as JSON strings so Arrow can load the files.
Each row carries its own ``license`` and ``source``.

    python3 -m marc.hf.export --release data/marc_release/final --out data/hf
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

LICENSES = {"marc": "apache-2.0", "general_instruction": "apache-2.0"}
SOURCES = {
    "marc": "MARC (Singularity Layer): open-weight LLM-authored, cross-family graded, code-validated",
    "warmup_tool_decision": "MaziyarPanahi/AgentToolDecisions-180K (upstream nvidia/When2Call, nvidia/Nemotron-SFT-Agentic-v2)",
    "general_instruction": "OpenAssistant/oasst2 (human-written)",
}


def flat(row: dict[str, Any]) -> dict[str, Any]:
    kind = row.get("kind", "marc")
    prov = row.get("provenance") or {}
    dumps = lambda v: json.dumps(v, ensure_ascii=False) if v is not None else None  # noqa: E731
    return {
        "id": row["id"],
        "kind": kind,
        "scenario_type": row.get("scenario_type") or row.get("task_family"),
        "decision_type": row.get("decision_type"),
        "topology": row.get("topology"),
        "messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]],
        "request_json": dumps(row.get("request")),
        "expected_decision_json": dumps(row.get("expected_decision")),
        "label_meta_json": dumps(row.get("label_meta")),
        "provenance_json": dumps(prov),
        "license": prov.get("license") or LICENSES.get(kind, "apache-2.0"),
        "source": SOURCES.get(kind, kind),
    }


def export(release: Path, out: Path) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for name, repo_dir in (("train", "MARC-train"), ("eval_unseen", "MARC-eval-unseen")):
        rows = [flat(json.loads(line)) for line in (release / f"{name}.jsonl").open(encoding="utf-8") if line.strip()]
        target = out / repo_dir / "data"
        target.mkdir(parents=True, exist_ok=True)
        split = "train" if name == "train" else "test"
        with (target / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if name == "train":  # per-source subsets, so users can rebuild other mixes
            for kind in ("marc", "warmup_tool_decision", "general_instruction"):
                sub = target.parent / "subsets" / kind
                sub.mkdir(parents=True, exist_ok=True)
                with (sub / "train.jsonl").open("w", encoding="utf-8") as fh:
                    for r in rows:
                        if r["kind"] == kind:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[repo_dir] = {
            "rows": len(rows),
            "kinds": dict(collections.Counter(r["kind"] for r in rows)),
            "decision_types": dict(collections.Counter(r["decision_type"] for r in rows if r["decision_type"])),
            "licenses": dict(collections.Counter(r["license"] for r in rows)),
        }
    return stats


CARDS = Path(__file__).parent / "cards"


def card_values(release: Path, catalog: Path, screen: Path) -> dict[str, Any]:
    rep = json.loads((release / "report.json").read_text())
    g = rep["gates"]
    marc_rows = [json.loads(line) for line in (release / "train.jsonl").open(encoding="utf-8") if '"kind": "marc"' in line]
    topo = collections.Counter(r.get("topology") for r in marc_rows if r.get("decision_type") == "workflow")
    cat = [json.loads(line) for line in catalog.open(encoding="utf-8") if line.strip()]
    release_ids = {json.loads(line)["id"] for name in ("train", "eval_unseen") for line in (release / f"{name}.jsonl").open(encoding="utf-8")}
    screened = flagged = 0
    if screen.exists():
        seen: dict[str, bool] = {}
        for line in screen.open(encoding="utf-8"):
            rec = json.loads(line)
            if "error" not in rec and rec["id"] in release_ids:
                seen[rec["id"]] = rec["flagged"]
        screened, flagged = len(seen), sum(seen.values())
    pct = lambda v: f"{v:.1%}"  # noqa: E731
    ev = rep["eval_shortcuts"]
    return {
        "total": rep["train_rows"]["total"], "n_marc": rep["train_rows"]["marc"], "n_warmup": rep["train_rows"]["warmup"],
        "n_general": rep["train_rows"]["general"], "n_eval": rep["eval_rows"],
        "marc_mix": ", ".join(f"{k} {pct(v)}" for k, v in g["share"].items()),
        "mix_line": " / ".join(pct(g["share"][k]) for k in ("single", "workflow", "abstain", "clarify")),
        "topologies": ", ".join(f"{k} {v}" for k, v in topo.most_common()),
        "catalog_services": f"{len(cat):,}",
        "evidence_services": f"{sum(1 for r in cat if (r.get('real_world_profile') or {}).get('evidence')):,}",
        "sc_cheap": g["shortcuts"]["cheapest"], "sc_top": g["shortcuts"]["top_rated"], "sc_first": g["shortcuts"]["first"],
        "sc_chance": g["shortcuts"]["chance"], "accepted": f"{g['accepted']:,}", "attempted": f"{g['attempted']:,}",
        "pass_rate": pct(g["pass_rate"]),
        "dup_exact": rep["dedup"]["marc_train_vs_eval_before_removal"]["exact"],
        "dup_near": rep["dedup"]["marc_train_vs_eval_before_removal"]["near"],
        "screen_line": (
            f"{screened:,} of {len(release_ids):,} rows screened (train + eval); {flagged} flagged, reviewed by hand"
            " (see `marc/reports/screen_review.json`); 1 harmful-intent row removed earlier by manual review"
        ) if screened else "not run",
        "wf_payment": pct(rep.get("theme_shares", {}).get("train_workflow_payment", 0.0)),
        "eval_mix": ", ".join(f"{k} {v}" for k, v in rep["eval_mix"].items()),
        "eval_sc": f"cheapest {ev['cheapest']}, top-rated {ev['top_rated']}, first {ev['first']} vs chance {ev['chance']}",
    }


def render_cards(out: Path, values: dict[str, Any]) -> None:
    for repo_dir in ("MARC-train", "MARC-eval-unseen"):
        text = (CARDS / f"{repo_dir}.md").read_text()
        (out / repo_dir / "README.md").write_text(text.format(**values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MARC release files for HuggingFace.")
    parser.add_argument("--release", default="data/marc_release/final")
    parser.add_argument("--out", default="data/hf")
    parser.add_argument("--catalog", default="data/catalog/enriched_catalog.jsonl")
    parser.add_argument("--screen", default="data/policy_screen/results.jsonl")
    args = parser.parse_args()
    stats = export(Path(args.release), Path(args.out))
    render_cards(Path(args.out), card_values(Path(args.release), Path(args.catalog), Path(args.screen)))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
