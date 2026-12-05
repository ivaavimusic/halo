"""The round-7 gate eval for one model in one process: a single vLLM engine serves every step.

    python3 -m marc.eval_lane --model <dir> --out <dir> --heldout <jsonl> --realworld <jsonl> --holdout <jsonl>
    python3 -m marc.eval_lane --prefetch   # fill the rows cache once before parallel lanes start

Steps and flags are the ones of the round-7 eval job (MARC-eval seeds 0-2, held-out dev with 100 MMLU rows,
typed-decisions, real-world 53, holdout 49), run through ``marc.eval_model.main`` and ``marc.typed_bench.main``
unchanged. ``vllm.LLM`` is swapped for a factory that returns one engine per process, sized by
``--gpu-mem`` so several lanes share one GPU. Dataset-viewer pages are cached in ``--rows-cache`` so parallel lanes
make no repeated API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import vllm

from marc import eval_model, typed_bench

_engine: dict = {}


def _install_shared_engine(gpu_mem: float, ready: Path | None) -> None:
    real = vllm.LLM

    def shared(**kw):
        if _engine.get("failed"):
            raise RuntimeError("the lane's engine failed to start")
        for attempt in range(3):  # a lane starting while another profiles memory can be refused; retry
            if "llm" in _engine:
                break
            try:
                _engine["llm"] = real(**kw, gpu_memory_utilization=gpu_mem)
            except (RuntimeError, ValueError) as e:
                if attempt == 2:
                    _engine["failed"] = True
                    raise
                print(f"engine start failed ({e}); retrying", flush=True)  # noqa: T201
                time.sleep(20)
                continue
            _engine["model"] = kw["model"]
            if ready:
                ready.touch()
        if kw["model"] != _engine["model"]:
            raise RuntimeError(f"one engine per lane: {_engine['model']} already loaded, asked for {kw['model']}")
        return _engine["llm"]

    vllm.LLM = shared


def _install_rows_cache(cache: Path) -> None:
    real = eval_model._server_rows
    cache.mkdir(parents=True, exist_ok=True)

    def cached(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
        key = hashlib.sha1(f"{dataset}|{config}|{split}|{offset}|{length}".encode()).hexdigest()
        f = cache / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        rows = real(dataset, config, split, offset, length)
        tmp = f.with_suffix(f".{time.time_ns()}.tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(f)
        return rows

    eval_model._server_rows = cached


def _run(entry, argv: list[str], name: str) -> int:
    sys.argv = ["marc", *argv]
    started = time.time()
    print(f"=== {name} start", flush=True)  # noqa: T201 - step marker in the lane log
    try:
        entry()
        rc = 0
    except Exception as e:  # noqa: BLE001 - one failed step must not lose the others; the rc is reported
        print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)  # noqa: T201
        rc = 1
    print(f"=== {name} rc {rc} {time.time() - started:.0f}s", flush=True)  # noqa: T201
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--heldout", default="")
    ap.add_argument("--realworld", default="")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--rows-cache", type=Path, default=Path("/tmp/rows-cache"))
    ap.add_argument("--ready", type=Path, help="touched once the engine is up")
    ap.add_argument("--prefetch", action="store_true")
    a = ap.parse_args()
    _install_rows_cache(a.rows_cache)
    if a.prefetch:
        for seed in (0, 1, 2):
            eval_model.general_items(seed, 1000)
        eval_model.general_items(0, 100)
        typed_bench.load_cases()
        eval_model.load_split(eval_model.EVAL_DATASET, "test")
        print("prefetch done", flush=True)  # noqa: T201
        return
    _install_shared_engine(a.gpu_mem, a.ready)
    o, m = a.out, a.model
    o.mkdir(parents=True, exist_ok=True)
    base = ["--backend", "vllm", "--model", m, "--schema-hint"]
    rcs = [_run(eval_model.main, [*base, "--seed", str(s), "--output", str(o / f"trained_hint_s{s}.json")],
                f"s{s}") for s in (0, 1, 2)]
    rcs.append(_run(eval_model.main, [*base, "--eval-file", a.heldout, "--perm-rows", "0", "--mmlu-rows", "100",
                                      "--output", str(o / "heldout_trained.json")], "heldout"))
    rcs.append(_run(typed_bench.main, ["--runtime", "vllm", "--model", m, "--out-dir", str(o / "typed")],
                    "typed"))
    for name, f in (("realworld", a.realworld), ("holdout", a.holdout)):
        rcs.append(_run(eval_model.main, [*base, "--eval-file", f, "--perm-rows", "0", "--mmlu-rows", "0",
                                          "--output", str(o / f"{name}.json")], name))
    (o / "lane_done.json").write_text(json.dumps({"model": m, "rcs": rcs}))
    sys.exit(1 if any(rcs) else 0)


if __name__ == "__main__":
    main()
