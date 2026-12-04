"""Run registry: one JSON line per job (training, eval, baseline, smoke) and a readable table rendered from it.

    python3 -m marc.runs.registry add --json '{"run_id": ..., ...}'   # append (or replace the row with that run_id)
    python3 -m marc.runs.registry render                               # rewrite marc/runs/README.md

Cost is the provider's bill where one exists, else the flavor's listed rate times the running time (``cost_basis``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
REGISTRY = HERE / "registry.jsonl"
README = HERE / "README.md"
COLUMNS = ("run_id", "kind", "start_utc", "minutes", "platform", "hardware", "commit", "seed", "cost_usd", "status", "headline")


def load() -> list[dict]:
    if not REGISTRY.exists():
        return []
    return [json.loads(line) for line in REGISTRY.read_text(encoding="utf-8").splitlines() if line.strip()]


def add(row: dict) -> None:
    rows = [r for r in load() if r["run_id"] != row["run_id"]] + [row]
    rows.sort(key=lambda r: r.get("start_utc", ""))
    REGISTRY.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def render() -> None:
    rows = load()
    total = sum(float(r.get("cost_usd") or 0) for r in rows)
    by_platform: dict[str, float] = {}
    for r in rows:
        by_platform[r.get("platform", "?")] = by_platform.get(r.get("platform", "?"), 0.0) + float(r.get("cost_usd") or 0)
    lines = [
        "# MARC run registry",
        "",
        "Every job of the project, one row each, rendered from `registry.jsonl` by `python3 -m marc.runs.registry render`.",
        "The JSON line holds the full record: image, config, dataset revisions, hyperparameters, metrics, artifacts, notes.",
        "",
        f"Total recorded cost: ${total:.2f} ("
        + ", ".join(f"{p} ${v:.2f}" for p, v in sorted(by_platform.items()))
        + ").",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for r in rows:
        cells = []
        for c in COLUMNS:
            v = r.get(c, "")
            cells.append(f"{v:.2f}" if c == "cost_usd" and isinstance(v, (int, float)) else str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    README.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="MARC run registry")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add").add_argument("--json", required=True)
    sub.add_parser("render")
    args = parser.parse_args()
    if args.cmd == "add":
        add(json.loads(args.json))
    render()


if __name__ == "__main__":
    main()
