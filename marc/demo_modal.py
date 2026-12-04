"""MARC on Modal: the decision API behind the demo app, and a single-stream latency benchmark on an H100.

    modal deploy marc/demo_modal.py                      # web API: POST /decide, GET /samples, /benchmarks, /health
    modal run marc/demo_modal.py::latency --gpu-rows 200   # batch-1 latency on an H100, writes a JSON report

Both run Halo's own vLLM image. The API scales to zero; a cold start loads the model in about a minute.
The rate limit keys on ``request.client.host``, the caller address Modal's web-endpoint guide documents; at the first
deploy, confirm with one request that it is the caller's address and not the proxy's.
"""

import json
import math
import re
import threading
import time
from collections import deque
from pathlib import Path

import modal

MODEL = "singularity-layer/Singularity-MARC-0.8B"
MODEL_REVISION = "ec819b0ac1deeed535f3aa8f929b0c29d8c12c6f"  # round-3 weights (round 1 is at tag round1)
HERE = Path(__file__).parent / "demo"
# Browser origins allowed to call the API: the Lovable app (preview and published) and local development.
CORS_ORIGINS = r"https://([a-z0-9-]+\.)*(lovable\.app|lovableproject\.com|lovable\.dev)|http://localhost(:\d+)?"
RATE_PER_MINUTE = 6  # per client address, per container: at least 10 addresses are needed to fill the global window
GLOBAL_RATE_PER_MINUTE = 60  # every caller together, per container: this is a public GPU endpoint
MAX_TRACKED_CLIENTS = 10_000
DECISION_RE = re.compile(r'"decision_type"\s*:\s*"[^"]*"|"selected_services"\s*:\s*\[[^\]]*\]')

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python=None)
    .entrypoint([])
    .add_local_file(HERE / "system_prompt.txt", "/srv/system_prompt.txt")
    .add_local_file(HERE / "samples.json", "/srv/samples.json")
    .add_local_file(HERE / "benchmarks.json", "/srv/benchmarks.json")
)
hf_cache = modal.Volume.from_name("marc-hf-cache", create_if_missing=True)
app = modal.App("marc-decision-api", image=image)


def _token_confidence(text: str, token_ids: list[int], logprobs: list, tokenizer) -> float | None:
    spans = [(m.start(), m.end()) for m in DECISION_RE.finditer(text)][:2]
    if not spans or not logprobs:
        return None
    pos, logp = 0, 0.0
    for tid, lp in zip(token_ids, logprobs, strict=False):
        end = pos + len(tokenizer.decode([tid]))
        if any(pos < b and end > a for a, b in spans):
            logp += lp[tid].logprob
        pos = end
    return round(math.exp(logp), 4)


def _validated(request: dict) -> dict:
    if not isinstance(request.get("intent"), str) or not request["intent"].strip():
        raise ValueError("intent (a non-empty string) is required")
    cands = request.get("candidates")
    if not isinstance(cands, list) or not 2 <= len(cands) <= 10 or not all(isinstance(c, dict) for c in cands):
        raise ValueError("candidates must be a list of 2 to 10 objects")
    if len({c.get("service_id") for c in cands}) != len(cands):
        raise ValueError("every candidate needs a distinct service_id")
    return {
        "intent": request["intent"],
        "candidates": cands,
        "natural_language_constraints": request.get("natural_language_constraints") or "",
        "structured_constraints": request.get("structured_constraints") or [],
        "max_total_budget_usd": request.get("max_total_budget_usd"),
        "context": request.get("context") or {},
    }


@app.cls(gpu="L4", volumes={"/root/.cache/huggingface": hf_cache}, scaledown_window=300, timeout=120, max_containers=2)
@modal.concurrent(max_inputs=8)
class MarcAPI:
    """One vLLM engine per container; a lock gives each decision the engine alone, so requests never share a batch."""

    @modal.enter()
    def load(self) -> None:
        from transformers import AutoTokenizer  # noqa: PLC0415 - exists only in the container image
        from vllm import LLM, SamplingParams  # noqa: PLC0415 - exists only in the container image

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
        self.llm = LLM(
            model=MODEL,
            revision=MODEL_REVISION,
            dtype="bfloat16",
            max_model_len=12288,
            gpu_memory_utilization=0.85,
            seed=0,
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>"], logprobs=0)
        self.system = Path("/srv/system_prompt.txt").read_text()
        self.samples = json.loads(Path("/srv/samples.json").read_text())
        self.benchmarks = json.loads(Path("/srv/benchmarks.json").read_text())
        self.engine_lock = threading.Lock()
        self.rate_lock = threading.Lock()
        self.by_client: dict[str, deque] = {}
        self.all_calls: deque = deque()
        self.logged_first_caller = False

    def decide(self, req: dict) -> dict:
        """Inference on a request ``_validated`` already accepted."""
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": json.dumps(req, ensure_ascii=False)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        started = time.time()
        with self.engine_lock:
            gen = self.llm.generate([prompt], self.params, use_tqdm=False)[0].outputs[0]
        decision = None
        start = gen.text.find("{")
        if start >= 0:
            try:
                decision, _ = json.JSONDecoder().raw_decode(gen.text[start:])
            except json.JSONDecodeError:
                decision = None
        return {
            "model": MODEL,
            "decision": decision,
            "decision_confidence": _token_confidence(gen.text, gen.token_ids, gen.logprobs, self.tokenizer),
            "raw": None if decision else gen.text,
            "latency_s": round(time.time() - started, 3),
        }

    def check_rate(self, client: str) -> str | None:
        """None when a valid request may run inference, else why not. The client's window is checked first and the
        global window is charged only for a call that will run, so refused or malformed requests cost nobody else."""
        now = time.time()
        with self.rate_lock:
            while self.all_calls and now - self.all_calls[0] > 60:
                self.all_calls.popleft()
            # Read the caller's window without inserting: a refused caller stores nothing.
            window = self.by_client.get(client)
            if window is not None:
                while window and now - window[0] > 60:
                    window.popleft()
                if len(window) >= RATE_PER_MINUTE:
                    return f"rate limit: {RATE_PER_MINUTE} decisions a minute"
            if len(self.all_calls) >= GLOBAL_RATE_PER_MINUTE:
                return f"the demo is busy: {GLOBAL_RATE_PER_MINUTE} decisions a minute in total, try again shortly"
            if window is None:
                if len(self.by_client) >= MAX_TRACKED_CLIENTS:
                    self.by_client = {k: v for k, v in self.by_client.items() if v and now - v[-1] <= 60}
                window = self.by_client[client] = deque()
            window.append(now)
            self.all_calls.append(now)
        return None

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException, Request  # noqa: PLC0415 - exists only in the container image
        from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415 - exists only in the container image

        api = FastAPI(title="MARC decision API")
        api.add_middleware(
            CORSMiddleware,
            allow_origin_regex=CORS_ORIGINS,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

        @api.get("/health")
        def health() -> dict:
            return {"ok": True, "model": MODEL}

        @api.get("/samples")
        def samples() -> list:
            return self.samples

        @api.get("/benchmarks")
        def benchmarks() -> dict:
            return self.benchmarks

        @api.post("/decide")
        def decide(request: dict, http: Request) -> dict:
            # Order matters: a refused request must not use the global budget that valid callers share.
            if len(json.dumps(request)) > 200_000:
                raise HTTPException(413, "request too large")
            try:
                req = _validated(request)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            # Modal documents request.client.host as the caller's address. The first call of a container logs it with the
            # forwarded headers once, to confirm on a live deploy which address the limit keys on.
            caller = http.client.host if http.client else "unknown"
            if not self.logged_first_caller:
                self.logged_first_caller = True
                print(f"first caller: client.host={caller} x-forwarded-for={http.headers.get('x-forwarded-for')}")  # noqa: T201
            refused = self.check_rate(caller)
            if refused:
                raise HTTPException(429, refused)
            return self.decide(req)

        return api


@app.function(gpu="H100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600)
def latency_rows(model: str, rows: list[dict]) -> dict:
    """Batch-1 latency (one request at a time) and batched throughput of one model on an H100."""
    import statistics  # noqa: PLC0415 - exists only in the container image

    from transformers import AutoTokenizer  # noqa: PLC0415 - exists only in the container image
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - exists only in the container image

    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, dtype="bfloat16", max_model_len=12288, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>"])
    prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in rows]
    llm.generate(prompts[:2], params, use_tqdm=False)  # warm-up
    single = []
    for p in prompts:
        t = time.time()
        llm.generate([p], params, use_tqdm=False)
        single.append(time.time() - t)
    t = time.time()
    outs = llm.generate(prompts, params, use_tqdm=False)
    batched = time.time() - t
    single.sort()
    import torch  # noqa: PLC0415 - exists only in the container image

    return {
        "model": model,
        "gpu": torch.cuda.get_device_name(0),
        "rows": len(rows),
        "batch1_latency_p50_s": round(statistics.median(single), 4),
        "batch1_latency_p95_s": round(single[int(0.95 * (len(single) - 1))], 4),
        "batched_seconds_per_row": round(batched / len(rows), 4),
        "mean_output_tokens": round(sum(len(o.outputs[0].token_ids) for o in outs) / len(outs), 1),
    }


@app.local_entrypoint()
def latency(gpu_rows: int = 200, out: str = "") -> None:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - exists only in the container image

    path = hf_hub_download("singularity-layer/MARC-eval-unseen", "data/test.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()][:gpu_rows]
    results = list(latency_rows.starmap([(MODEL, rows), ("Qwen/Qwen3.5-0.8B", rows)]))
    report = json.dumps(results, indent=2)
    print(report)  # noqa: T201 - the entrypoint's result
    if out:
        Path(out).write_text(report)
