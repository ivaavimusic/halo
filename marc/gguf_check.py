"""Check a GGUF build of MARC against the bf16 model: score it on MARC-eval-unseen through a llama.cpp server and
count the decisions that match the bf16 run.

    llama-server -m Singularity-MARC-0.8B-Q8_0.gguf --port 8080 -c 12288 -ngl 99 --parallel 8
    python3 -m marc.gguf_check --url http://127.0.0.1:8080 --eval-file test.jsonl --reference bf16.outputs.jsonl \
        --out report.json

Stdlib only (the llama.cpp image has no extra Python packages). Greedy, same prompts as ``marc.eval_model``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marc.model_scoring import _to_decision, decision_signature, parse_decision, score, with_schema_hint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--reference", default="", help="bf16 outputs.jsonl from marc.eval_model to compare with")
    parser.add_argument("--out", required=True)
    parser.add_argument("--schema-hint", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    def run(row: dict) -> tuple[str, str, float]:
        messages = with_schema_hint(row["messages"]) if args.schema_hint else row["messages"][:2]
        body = json.dumps({"messages": messages, "temperature": 0, "max_tokens": 1024, "seed": 0}).encode()
        req = urllib.request.Request(
            f"{args.url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        started = time.time()
        with urllib.request.urlopen(req, timeout=600) as resp:
            text = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
        return row["id"], text, time.time() - started

    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, rows))
    outputs = {rid: text for rid, text, _ in results}
    report = {"url": args.url, "schema_hint": args.schema_hint, "marc": score(rows, outputs)}
    report["latency_p50_s"] = round(statistics.median(lat for _, _, lat in results), 3)
    report["wall_minutes"] = round((time.time() - started) / 60, 1)
    if args.reference:
        ref = {
            json.loads(line)["id"]: json.loads(line)["text"]
            for line in Path(args.reference).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

        def sig(text: str) -> tuple | None:
            d = parse_decision(text)
            return decision_signature(_to_decision(d)) if d else None

        same = sum(1 for rid in outputs if rid in ref and sig(outputs[rid]) == sig(ref[rid]))
        report["decisions_matching_bf16"] = f"{same}/{len(outputs)}"
    Path(args.out).write_text(json.dumps(report, indent=2))
    Path(args.out).with_suffix(".outputs.jsonl").write_text(
        "".join(json.dumps({"id": r, "text": t}) + "\n" for r, t in outputs.items())
    )
    print(json.dumps(report, indent=2))  # noqa: T201 - the CLI's result


if __name__ == "__main__":
    main()
