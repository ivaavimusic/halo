"""Score Clef-family typed-decision models (Singularity-xMESH-0.8B, Cloudflare/clef-flash) on MARC-eval-unseen.

    python3 -m marc.clef_baseline --model singularity-layer/Singularity-xMESH-0.8B --out-dir <dir> --max-length 8192

Each model runs through the ``joint_schema_model.py`` its own release ships (``load_release_model`` + ``systemone``),
one request at a time on the GPU, on the typed payload every typed-decision model receives. Benchmark-only: it is
not part of the training or the submission's eval command.
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from marc.eval_model import EVAL_DATASET, load_split
from marc.typed_decisions import score_typed, typed_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-length", type=int, default=16384, help="state + schema tokens; longer states are cut")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eval-file", help="local JSONL in MARC-eval format instead of MARC-eval-unseen")
    args = parser.parse_args()

    path = snapshot_download(args.model)
    sys.path.insert(0, path)
    runtime = importlib.import_module("joint_schema_model")
    model, processor = runtime.load_release_model(path, device="cuda", dtype=torch.bfloat16)
    rows = (
        [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.eval_file
        else load_split(EVAL_DATASET, "test")
    )
    if args.limit:
        rows = rows[: args.limit]

    results, latencies, truncated = [], [], 0
    runtime.systemone(model, processor, {"model": "m", **typed_payload(rows[0])}, max_length=args.max_length)  # warm-up
    for row in rows:
        request = {"model": args.model, **typed_payload(row)}
        torch.cuda.synchronize()
        started = time.time()
        response = runtime.systemone(model, processor, request, max_length=args.max_length)
        torch.cuda.synchronize()
        latencies.append(time.time() - started)
        truncated += int(response["usage"]["input_tokens"] >= args.max_length)
        a = response["answers"]
        results.append(
            {
                "id": row["id"],
                "decision": a["decision"]["choice"],
                "service": a["service"]["choice"],
                "confidence": a["decision"]["confidence"],
                "input_tokens": response["usage"]["input_tokens"],
            }
        )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    latencies.sort()
    report = {
        "model": args.model,
        "max_length": args.max_length,
        "rows_truncated": truncated,
        "typed": score_typed(rows, {r["id"]: r for r in results}),
        "latency_p50_s": round(statistics.median(latencies), 4),
        "latency_p95_s": round(latencies[int(0.95 * (len(latencies) - 1))], 4),
        "gpu": torch.cuda.get_device_name(0),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))  # noqa: T201 - the CLI's result


if __name__ == "__main__":
    main()
