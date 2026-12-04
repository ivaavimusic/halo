"""Score Laya (convaiinnovations/laya, ``pip install laya``) on MARC-eval-unseen through the shared typed payload.

    python3 -m marc.laya_baseline --eval-file <test.jsonl> --out-dir <dir> [--model multilingual --max-len 8192]

Benchmark-only: Laya is never a dependency of training or of the submission's eval. ``Router`` is Laya's shipped,
recommended entry point; ``--model multilingual --max-len 8192`` is its documented long-document setting.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from marc.typed_decisions import score_typed, typed_payload


def main() -> None:
    from laya import Router  # noqa: PLC0415 - installed only in the benchmark job

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="", help="Router model override, e.g. multilingual")
    parser.add_argument("--max-len", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    router = Router(preload=True)
    kwargs = {k: v for k, v in {"model": args.model, "max_len": args.max_len}.items() if v}
    results, latencies = [], []
    for row in rows:
        payload = typed_payload(row)
        started = time.time()
        r = router.predict(json.dumps(payload["state"], ensure_ascii=False), payload["questions"], **kwargs)
        latencies.append(time.time() - started)
        a = r["answers"]
        results.append(
            {
                "id": row["id"],
                "decision": a["decision"]["choice"],
                "service": a["service"]["choice"],
                "confidence": float(a["decision"].get("confidence") or 0.0),
                "routed_model": (r.get("routing") or {}).get("model"),
            }
        )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    latencies.sort()
    report = {
        "model": f"laya Router {args.model or 'default'}" + (f" max_len={args.max_len}" if args.max_len else ""),
        "typed": score_typed(rows, {r["id"]: r for r in results}),
        "latency_p50_s": round(statistics.median(latencies), 4),
        "latency_p95_s": round(latencies[int(0.95 * (len(latencies) - 1))], 4),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))  # noqa: T201 - the CLI's result


if __name__ == "__main__":
    main()
