"""Score a hosted general model on MARC-eval-unseen with the exact prompts the trained model reads.

    python3 -m marc.api_baseline --provider nebius --model Qwen/Qwen3.8-27B --out-dir <dir> --cap-usd 5

Greedy (temperature 0), one call per row, spend capped through ``marc.llm_clients``. Writes raw outputs, per-call
latency and the same reports as ``marc.eval_model`` (full decision metrics and the typed-decision projection).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marc.llm_clients import SpendLedger, chat
from marc.model_scoring import score, with_schema_hint
from marc.typed_decisions import answers_from_generation, score_typed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-file", required=True, help="MARC-eval-unseen test.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cap-usd", type=float, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--schema-hint", action="store_true", help="append the output schema to the system prompt")
    parser.add_argument("--no-thinking", action="store_true", help="send chat_template_kwargs enable_thinking=false")
    parser.add_argument("--extra-json", default="", help='extra request body fields, e.g. \'{"reasoning": {"effort": "low"}}\'')
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger = SpendLedger(out / "spend.jsonl", {args.provider: args.cap_usd})
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    if args.extra_json:
        extra.update(json.loads(args.extra_json))
    extra = extra or None

    def run(row: dict) -> dict:
        started = time.time()
        try:
            messages = with_schema_hint(row["messages"]) if args.schema_hint else row["messages"][:2]
            text, usage = chat(
                args.provider,
                args.model,
                messages,
                ledger,
                max_tokens=args.max_tokens,
                temperature=0.0,
                json_mode=False,
                tag="marc-eval-baseline",
                extra=extra,
                timeout=args.timeout,
            )
            error = ""
        except Exception as exc:  # noqa: BLE001 - a failed call is scored as no decision and reported
            text, usage, error = "", {}, str(exc)[:300]
        return {
            "id": row["id"],
            "text": text,
            "latency_s": round(time.time() - started, 3),
            "usage": usage,
            "error": error,
        }

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, rows))
    (out / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    texts = {r["id"]: r["text"] for r in results}
    latencies = sorted(r["latency_s"] for r in results if not r["error"])
    report = {
        "model": f"{args.provider}:{args.model}",
        "schema_hint": args.schema_hint,
        "marc": score(rows, texts),
        "typed": score_typed(rows, {rid: answers_from_generation(t) for rid, t in texts.items()}),
        "errors": sum(1 for r in results if r["error"]),
        "latency_p50_s": statistics.median(latencies) if latencies else None,
        "latency_p95_s": latencies[int(0.95 * (len(latencies) - 1))] if latencies else None,
        "spend": ledger.summary(),
        "usd_per_call": round(sum(ledger.spent_usd.values()) / max(1, len(rows)), 6),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))  # noqa: T201 - the CLI's result


if __name__ == "__main__":
    main()
