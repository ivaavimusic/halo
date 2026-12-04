"""Speed, memory and accuracy of a MARC checkpoint on one machine, on 100 fixed MARC-eval-unseen rows.

    python3 -m marc.speed_bench --model <hub id or path> --runtime vllm --hourly-usd 5.0 --out report.json
    python3 -m marc.speed_bench --model <...> --runtime transformers-cpu --hourly-usd 0.03 --out report.json

Rows: the first 100 MARC-eval-unseen test rows by id, schema hint, greedy, at most 1,024 new tokens.
- batch 1: each row alone, one after another -> p50 / p95 seconds per decision.
- batched: all 100 at once (vLLM schedules them) -> decisions per second; on CPU, batch-1 throughput is used.
- peak memory: the GPU's highest used memory (NVML, sampled every 50 ms) with vLLM's KV cache fixed at 4 GiB so
  machines are comparable; on CPU, the process's peak resident memory.
- $/1k decisions: the machine's hourly price / batched decisions per hour x 1000.
- accuracy: exact decision match on the 100 rows (marc.model_scoring.score).
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import threading
import time
from pathlib import Path

from marc.model_scoring import score, with_schema_hint

N_ROWS = 100
MAX_NEW = 1024


def fixed_rows(eval_file: str | None) -> list[dict]:
    if eval_file:
        rows = [json.loads(x) for x in Path(eval_file).read_text().splitlines() if x.strip()]
    else:
        from marc.eval_model import EVAL_DATASET, load_split  # noqa: PLC0415

        rows = load_split(EVAL_DATASET, "test")
    rows = sorted(rows, key=lambda r: r["id"])[:N_ROWS]
    return [{**r, "messages": with_schema_hint(r["messages"])} for r in rows]


class GpuPeak:
    def __init__(self) -> None:
        import pynvml  # noqa: PLC0415

        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        self.base = self.used()
        self.peak, self.stop = self.base, False
        threading.Thread(target=self.loop, daemon=True).start()

    def used(self) -> int:
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used

    def loop(self) -> None:
        while not self.stop:
            self.peak = max(self.peak, self.used())
            time.sleep(0.05)

    def name(self) -> str:
        n = self.nv.nvmlDeviceGetName(self.h)
        return n.decode() if isinstance(n, bytes) else n


def run_vllm(model: str, rows: list[dict], dtype: str) -> dict:
    import vllm  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    peak = GpuPeak()
    llm = LLM(model=model, dtype=dtype, max_model_len=12288, kv_cache_memory_bytes=4 * 1024**3,
              enable_prefix_caching=False, seed=0, max_num_seqs=128)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in rows]
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW)
    llm.generate(prompts[:2], sp, use_tqdm=False)  # warm-up (compile, graphs)
    lat, outs = [], {}
    for r, p in zip(rows, prompts, strict=True):
        t = time.perf_counter()
        o = llm.generate([p], sp, use_tqdm=False)[0]
        lat.append(time.perf_counter() - t)
        outs[r["id"]] = o.outputs[0].text
    t = time.perf_counter()
    batched = llm.generate(prompts, sp, use_tqdm=False)
    wall = time.perf_counter() - t
    peak.stop = True
    gen_tokens = sum(len(o.outputs[0].token_ids) for o in batched)
    return {"runtime": f"vllm {vllm.__version__}", "hardware": peak.name(), "dtype": dtype, "latencies": lat,
            "batched_decisions_per_s": len(rows) / wall, "batched_output_tokens_per_s": gen_tokens / wall,
            "peak_memory_gb": round(peak.peak / 1e9, 2), "memory_note": "GPU used, KV cache fixed at 4 GiB",
            "outputs": outs}


def run_cpu(model: str, rows: list[dict]) -> dict:
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).eval()
    lat, outs = [], {}
    for r in rows:
        text = tok.apply_chat_template(r["messages"][:2], add_generation_prompt=True, tokenize=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        t = time.perf_counter()
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
        lat.append(time.perf_counter() - t)
        outs[r["id"]] = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e9 if platform.system() == "Darwin" else rss * 1024 / 1e9
    return {"runtime": f"transformers {transformers.__version__} (torch {torch.__version__}, CPU, bf16)",
            "hardware": f"CPU {platform.processor() or platform.machine()} x{torch.get_num_threads()} threads",
            "dtype": "bfloat16", "latencies": lat, "batched_decisions_per_s": len(rows) / sum(lat),
            "peak_memory_gb": round(rss_gb, 2), "memory_note": "process peak RSS; batch 1 (no batching on CPU)",
            "outputs": outs}


def run_llamacpp(url: str, pid: int, rows: list[dict], parallel: int) -> dict:
    """A running llama-server (``--parallel N -c <12288 x N>``): batch 1 = one request at a time; batched = N at once."""
    import subprocess  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    peak = {"rss": 0, "stop": False}

    def sample() -> None:
        while not peak["stop"]:
            if platform.system() == "Darwin":  # top's MEM is the physical footprint, which includes Metal buffers
                out = subprocess.run(["top", "-l", "1", "-pid", str(pid), "-stats", "mem"], capture_output=True,
                                     text=True).stdout.strip().splitlines()
                val = out[-1].strip().rstrip("+-") if out else ""
                mult = {"K": 1e3, "M": 1e6, "G": 1e9}.get(val[-1:], 0)
                if mult:
                    peak["rss"] = max(peak["rss"], int(float(val[:-1]) * mult))
            else:
                out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
                if out:
                    peak["rss"] = max(peak["rss"], int(out) * 1024)
            time.sleep(0.1)

    threading.Thread(target=sample, daemon=True).start()

    def call(r: dict) -> tuple[str, str, float]:
        body = json.dumps({"messages": r["messages"][:2], "temperature": 0, "max_tokens": MAX_NEW, "seed": 0}).encode()
        req = urllib.request.Request(f"{url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=900) as resp:
            text = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
        return r["id"], text, time.perf_counter() - t

    call(rows[0])  # warm-up
    res = [call(r) for r in rows]
    t = time.perf_counter()
    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(call, rows))
    wall = time.perf_counter() - t
    peak["stop"] = True
    try:
        with urllib.request.urlopen(f"{url}/props", timeout=30) as resp:
            props = json.loads(resp.read())
    except Exception:  # noqa: BLE001 - mlx_lm.server has no /props
        props = {}
    return {"runtime": f"llama.cpp server {props.get('build_info', '')}" if props else "OpenAI-compatible server",
            "hardware": platform.platform(), "dtype": Path(props.get("model_path", "")).name,
            "latencies": [x[2] for x in res],
            "batched_decisions_per_s": len(rows) / wall, "peak_memory_gb": round(peak["rss"] / 1e9, 2),
            "memory_note": f"server process peak physical footprint (unified memory, incl. GPU buffers), {parallel} concurrent requests",
            "outputs": {x[0]: x[1] for x in res}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--runtime", choices=["vllm", "transformers-cpu", "llamacpp"], default="vllm")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--hourly-usd", type=float, required=True)
    ap.add_argument("--eval-file")
    ap.add_argument("--label", default="")
    ap.add_argument("--runtime-name", default="", help="overrides the reported runtime (server-based runtimes)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = fixed_rows(a.eval_file)
    if a.runtime == "vllm":
        res = run_vllm(a.model, rows, a.dtype)
    elif a.runtime == "llamacpp":
        res = run_llamacpp(a.url, a.server_pid, rows, a.parallel)
    else:
        res = run_cpu(a.model, rows)
    if a.runtime_name:
        res["runtime"] = a.runtime_name
    lat = sorted(res.pop("latencies"))
    outs = res.pop("outputs")
    acc = score(rows, outs)
    per_hour = res["batched_decisions_per_s"] * 3600
    report = {"label": a.label, "model": a.model, "rows": len(rows), **res,
              "p50_s": round(statistics.median(lat), 3), "p95_s": round(lat[int(0.95 * (len(lat) - 1))], 3),
              "batched_decisions_per_s": round(res["batched_decisions_per_s"], 3),
              "hourly_usd": a.hourly_usd, "usd_per_1k_decisions": round(a.hourly_usd / per_hour * 1000, 4),
              "exact_match": acc["exact_match"], "valid_json_rate": acc["valid_json_rate"],
              "hard_violation_rate": acc["hard_violation_rate"], "date": time.strftime("%Y-%m-%d")}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    out.with_suffix(".outputs.jsonl").write_text("".join(json.dumps({"id": k, "text": v}) + "\n" for k, v in outs.items()))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
