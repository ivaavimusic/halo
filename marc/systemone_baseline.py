"""Score a SystemOne typed-decision API (Jev) on MARC-eval-unseen through the shared typed payload.

    python3 -m marc.systemone_baseline --eval-file <test.jsonl> --out-dir <dir> --model jev-latest
    python3 -m marc.systemone_baseline --api-url http://127.0.0.1:8008/v1/systemone --model kev-latest ...  # local Kev

The key is read from ``TYPESAFE_API_KEY`` (a local server takes any key); it is never written out. Each row is one request with the payload
``marc.typed_decisions.typed_payload`` builds, identical for every typed-decision model.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marc.typed_decisions import score_typed, typed_payload

API = "https://api.typesafe.ai/v1/systemone"


def answers_from_systemone(response: dict) -> dict:
    """``decision``/``service`` answers and the decision's probability from a SystemOne response (``choice`` with
    ``probabilities``; older clients wrote ``answer``)."""
    answers = response.get("answers") or {}

    def pick(question: dict) -> str | None:
        return question.get("choice", question.get("answer"))

    decision, service = answers.get("decision") or {}, answers.get("service") or {}
    choice = pick(decision)
    probs = decision.get("probabilities") or {}
    confidence = probs.get(choice) if choice in probs else decision.get("confidence")
    return {"decision": choice, "service": pick(service), "confidence": float(confidence or 0.0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="jev-latest")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-url", default=API)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--rescore", default="", help="score a saved outputs.jsonl instead of calling the API")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    key = os.environ.get("TYPESAFE_API_KEY") or "local"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def run(row: dict) -> dict:
        body = json.dumps({"model": args.model, **typed_payload(row)}).encode()
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "marc-eval/1.0"}
        started = time.time()
        for attempt in range(3):
            try:
                req = urllib.request.Request(args.api_url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    raw = json.loads(resp.read().decode())
                return {"id": row["id"], "response": raw, "latency_s": round(time.time() - started, 3), "error": ""}
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503) and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                return {
                    "id": row["id"],
                    "response": {},
                    "latency_s": None,
                    "error": f"HTTP {exc.code}: {exc.read()[:200]!r}",
                }
            except (TimeoutError, urllib.error.URLError) as exc:
                if attempt < 2:
                    continue
                return {"id": row["id"], "response": {}, "latency_s": None, "error": str(exc)[:200]}
        return {"id": row["id"], "response": {}, "latency_s": None, "error": "retries exhausted"}

    if args.rescore:
        saved = [
            json.loads(line) for line in Path(args.rescore).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        results = [r for r in saved if r["id"] in {row["id"] for row in rows}]
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(run, rows))
    (out / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    latencies = sorted(r["latency_s"] for r in results if r["latency_s"] is not None)
    report = {
        "model": args.model,
        "api_url": args.api_url,
        "typed": score_typed(rows, {r["id"]: answers_from_systemone(r["response"]) for r in results}),
        "errors": sum(1 for r in results if r["error"]),
        "latency_p50_s": statistics.median(latencies) if latencies else None,
        "latency_p95_s": latencies[int(0.95 * (len(latencies) - 1))] if latencies else None,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))  # noqa: T201 - the CLI's result


if __name__ == "__main__":
    main()
