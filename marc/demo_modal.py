"""MARC on Modal: the decision API behind the demo app, and a single-stream latency benchmark on an H100.

    modal deploy marc/demo_modal.py                      # web API: POST /decide, GET /samples, /benchmarks, /health
    modal run marc/demo_modal.py::latency --gpu-rows 200   # batch-1 latency on an H100, writes a JSON report
    modal run marc/demo_modal.py::parity --url <api url>  # deployed answers against eval_model.py's vLLM settings

The public API (``web``) is a small CPU container: it answers /health, /samples, /benchmarks and CORS preflights
itself, validates and rate-limits each POST /decide, and only then calls the GPU class. Both scale to zero.
The GPU side runs Halo's own vLLM image on one L4 (no container, no cost, when idle). A cold
start restores a CPU + GPU memory snapshot of an engine that has already loaded, compiled and warmed up, so it skips
the model load: about 16 s to a ready container (measured 2026-12-08). Modal takes that snapshot on the first two or
three starts after each deploy, which load from scratch and take one to two minutes.
The rate limit keys on ``request.client.host``, the caller address Modal's web-endpoint guide documents (confirmed on
the live deploy: it is the caller's public address, not a proxy's).
"""

import hmac
import json
import math
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

import modal

MODEL = "singularity-layer/Singularity-MARC-0.8B"
MODEL_REVISION = "ec819b0ac1deeed535f3aa8f929b0c29d8c12c6f"  # round-3 weights (round 1 is at tag round1)
HERE = Path(__file__).parent / "demo"
# Browser origins allowed to call the API: the Lovable app (preview and published), Singularity Layer's sites
# (x402layer.cc and singularitylayer.cc with every subdomain: Singularity Studio at studio.x402layer.cc, the demo at
# marc.singularitylayer.cc) and local development.
# Starlette matches the whole origin, so a look-alike such as x402layer.cc.evil.example is refused.
CORS_ORIGINS = (
    r"https://([a-z0-9-]+\.)*(lovable\.app|lovableproject\.com|lovable\.dev|x402layer\.cc|singularitylayer\.cc)"
    r"|http://localhost(:\d+)?"
)
# Measured warm, one decision at a time (2026-12-08): L4 1.6 to 3.0 s, A10G 1.1 to 2.6 s (longer answers take longer).
# The A10G is about 20% faster for 34% more an hour, so the L4 is the cheaper per decision and per idle minute.
MAX_MODEL_LEN = 12288
GPU = "L4"
SCALEDOWN_SECONDS = 60  # idle time before the container stops and billing ends
RATE_PER_MINUTE = 6  # per client address, per container: at least 10 addresses are needed to fill the global window
GLOBAL_RATE_PER_MINUTE = 60  # every caller together, per container: this is a public GPU endpoint
MAX_TRACKED_CLIENTS = 10_000
DECISION_RE = re.compile(r'"decision_type"\s*:\s*"[^"]*"|"selected_services"\s*:\s*\[[^\]]*\]')

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python=None)
    .entrypoint([])
    # Halo's sitecustomize shadows Modal's, so the client must be installed in the image (human-docs/modal.md).
    # Modal reads the image's Python version from `python`, and the image has only `python3`.
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
        "ln -sf /usr/bin/python3 /usr/local/bin/python",
    )
    # The image already fills /root/.cache/huggingface, and Modal mounts a Volume only on an empty path.
    # The engine runs in the API's own process (no EngineCore subprocess), which a GPU snapshot restores more simply.
    .env({"HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm", "HF_XET_HIGH_PERFORMANCE": "1",
          "TORCHINDUCTOR_COMPILE_THREADS": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    .add_local_file(HERE / "system_prompt.txt", "/srv/system_prompt.txt")
    .add_local_file(HERE / "samples.json", "/srv/samples.json")
    .add_local_file(HERE / "benchmarks.json", "/srv/benchmarks.json")
)
hf_cache = modal.Volume.from_name("marc-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("marc-vllm-cache", create_if_missing=True)  # torch.compile output, reused
VOLUMES = {"/cache/hf": hf_cache, "/cache/vllm": vllm_cache}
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


@app.cls(
    gpu=GPU,
    volumes=VOLUMES,
    min_containers=0,  # scale to zero: nothing runs, nothing is billed, between visits
    max_containers=1,  # one engine at most: a burst queues instead of renting a second GPU
    buffer_containers=0,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=120,
    startup_timeout=600,  # a start that takes the snapshot loads and compiles from scratch
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=8)
class MarcAPI:
    """One vLLM engine per container; a lock gives each decision the engine alone, so requests never share a batch."""

    @modal.enter(snap=True)
    def load(self) -> None:
        """Runs once per snapshot: load, compile and warm the engine, then sleep it (weights to CPU memory, KV cache
        freed) so the snapshot is small. Restores skip all of this."""
        from transformers import AutoTokenizer  # noqa: PLC0415 - exists only in the container image
        from vllm import LLM, SamplingParams  # noqa: PLC0415 - exists only in the container image

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
        self.llm = LLM(
            model=MODEL,
            revision=MODEL_REVISION,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=0.6,  # one decision at a time needs a small KV cache; less to allocate on wake
            max_num_seqs=4,  # fewer CUDA graphs to capture; the engine lock runs one request at a time anyway
            enable_sleep_mode=True,
            seed=0,
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>"], logprobs=0)
        self.system = Path("/srv/system_prompt.txt").read_text()
        self.samples = json.loads(Path("/srv/samples.json").read_text())
        for sample in self.samples[:2]:  # real-length requests, so the first visitor pays no compile
            self.llm.generate([self.prompt(_validated(sample["request"]))], self.params, use_tqdm=False)
        self.llm.sleep(level=1)

    @modal.enter(snap=False)
    def wake(self) -> None:
        self.llm.wake_up()
        self.llm.reset_prefix_cache()
        self.engine_lock = threading.Lock()

    def prompt(self, req: dict) -> str:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": json.dumps(req, ensure_ascii=False)},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @modal.method()
    def decide(self, req: dict) -> dict:
        """Inference on a request ``_validated`` already accepted (by ``web``, which also rate-limits)."""
        prompt = self.prompt(req)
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


    @modal.method()
    def chat(self, messages: list, temperature: float, max_tokens: int) -> dict:
        """Plain OpenAI-style chat on the same bf16 weights, for the Grid (the orchestrator's hosted provider).
        No system prompt is added: the caller's messages go through the model's own chat template."""
        from vllm import SamplingParams  # noqa: PLC0415 - exists only in the container image

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n_prompt = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if n_prompt + max_tokens > MAX_MODEL_LEN:
            return {"error": "context", "prompt_tokens": n_prompt}
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=["<|im_end|>"])
        started = time.time()
        with self.engine_lock:
            out = self.llm.generate([prompt], params, use_tqdm=False)[0]
        gen = out.outputs[0]
        return {
            "content": gen.text,
            "finish_reason": "length" if gen.finish_reason == "length" else "stop",
            "prompt_tokens": len(out.prompt_token_ids),
            "completion_tokens": len(gen.token_ids),
            "latency_s": round(time.time() - started, 3),
        }


class RateLimiter:
    """Per-caller and global decisions a minute. A caller's window is checked first and the global window is charged
    only for a call that will run, so refused or malformed requests cost nobody else."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.by_client: dict[str, deque] = {}
        self.all_calls: deque = deque()

    def check(self, client: str) -> str | None:
        """None when a valid request may run inference, else why not."""
        now = time.time()
        with self.lock:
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


def caller_address(http, proxy_key: str) -> str:
    """The address the rate limit keys on. Behind the marc-api.x402layer.cc Worker every request comes from Cloudflare,
    so the Worker sends the visitor's address in x-marc-client-ip with the shared key in x-marc-proxy-key; that address
    is used only when the key matches (constant-time compare). Anyone else gets the address Modal reports."""
    sent_key = http.headers.get("x-marc-proxy-key", "")
    forwarded = http.headers.get("x-marc-client-ip", "").strip()
    if proxy_key and forwarded and hmac.compare_digest(sent_key.encode(), proxy_key.encode()):
        return forwarded
    return http.client.host if http.client else "unknown"


PAID_GLOBAL_PER_MINUTE = 120  # paid decisions a minute across all payers (one GPU container serves them)


def from_proxy(http, proxy_key: str) -> bool:
    """True when the request carries the shared key only the marc-api Worker holds (constant-time compare)."""
    sent_key = http.headers.get("x-marc-proxy-key", "")
    return bool(proxy_key) and hmac.compare_digest(sent_key.encode(), proxy_key.encode())


def make_api(limiter: RateLimiter, decide, samples: list, benchmarks: dict, proxy_key: str = "", require_proxy: bool = False,
             chat=None, grid_key: str = ""):
    """The public API. ``decide`` runs inference on a request ``_validated`` accepted; everything else answers here,
    on the CPU, so only an accepted POST /decide ever wakes the GPU.

    ``require_proxy``: POST /decide answers 403 unless it comes through the marc-api Worker (shared key). The Worker is
    where payment and the demo limit are enforced, so the raw modal.run URL can not be used to skip either. A request
    with ``x-marc-paid: 1`` from the Worker (it only sets that for a signed, paid call) skips the demo rate limit."""
    from fastapi import FastAPI, HTTPException, Request  # noqa: PLC0415 - exists only in the container image
    from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415 - exists only in the container image

    api = FastAPI(title="MARC decision API")
    api.add_middleware(
        CORSMiddleware,
        allow_origin_regex=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    logged_first_caller = threading.Event()
    paid_calls: deque = deque()  # time of each paid decision in the last minute: a ceiling over ALL payers
    paid_lock = threading.Lock()

    @api.get("/health")
    def health() -> dict:
        return {"ok": True, "model": MODEL}

    @api.get("/samples")
    def get_samples() -> list:
        return samples

    @api.get("/benchmarks")
    def get_benchmarks() -> dict:
        return benchmarks

    @api.post("/decide")
    def post_decide(request: dict, http: Request) -> dict:
        # Order matters: a refused request must not use the global budget that valid callers share.
        if len(json.dumps(request)) > 200_000:
            raise HTTPException(413, "request too large")
        try:
            req = _validated(request)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        via_proxy = from_proxy(http, proxy_key)
        if require_proxy and not via_proxy:
            raise HTTPException(403, "use https://marc-api.x402layer.cc")
        if via_proxy and http.headers.get("x-marc-paid") == "1":
            # Paid by the caller: priced per call (payers are limited upstream), but one ceiling bounds the GPU bill
            # whatever happens upstream.
            now = time.monotonic()
            with paid_lock:
                while paid_calls and now - paid_calls[0] > 60:
                    paid_calls.popleft()
                if len(paid_calls) >= PAID_GLOBAL_PER_MINUTE:
                    raise HTTPException(429, "busy: try again shortly")
                paid_calls.append(now)
            return decide(req)
        caller = caller_address(http, proxy_key)
        if not logged_first_caller.is_set():
            logged_first_caller.set()
            print(f"first caller: key={caller} client.host={http.client.host if http.client else None}")  # noqa: T201
        refused = limiter.check(caller)
        if refused:
            raise HTTPException(429, refused)
        return decide(req)

    chat_calls: deque = deque()  # time of each Grid chat call in the last minute: a ceiling over the whole route
    chat_lock = threading.Lock()

    @api.post("/v1/chat/completions")
    def post_chat(request: dict, http: Request) -> dict:
        """OpenAI-style chat for the Singularity Layer orchestrator ONLY (shared secret x-marc-grid-key, constant-time
        compare; with no key configured the route is closed). Payment and metering happen in the orchestrator."""
        sent = http.headers.get("x-marc-grid-key", "")
        if chat is None or not grid_key or not hmac.compare_digest(sent.encode(), grid_key.encode()):
            raise HTTPException(403, "forbidden")
        if len(json.dumps(request)) > 200_000:
            raise HTTPException(413, "request too large")
        messages = request.get("messages")
        if (
            not isinstance(messages, list)
            or not 1 <= len(messages) <= 64
            or not all(
                isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and isinstance(m.get("content"), str)
                for m in messages
            )
        ):
            raise HTTPException(400, "messages must be 1 to 64 {role, content} objects with string content")
        temperature = request.get("temperature", 0.0)
        max_tokens = request.get("max_tokens", 1024)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise HTTPException(400, "temperature must be a number from 0 to 2")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 4096:
            raise HTTPException(400, "max_tokens must be an integer from 1 to 4096")
        now = time.monotonic()
        with chat_lock:
            while chat_calls and now - chat_calls[0] > 60:
                chat_calls.popleft()
            if len(chat_calls) >= PAID_GLOBAL_PER_MINUTE:
                raise HTTPException(429, "busy: try again shortly")
            chat_calls.append(now)
        result = chat([{"role": m["role"], "content": m["content"]} for m in messages], float(temperature), max_tokens)
        if result.get("error") == "context":
            raise HTTPException(400, "prompt plus max_tokens is over the context window")
        return {
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": result["content"]},
                 "finish_reason": result["finish_reason"]}
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
            "latency_s": result["latency_s"],
        }

    return api


web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]==0.115.12")
    .add_local_file(HERE / "samples.json", "/srv/samples.json")
    .add_local_file(HERE / "benchmarks.json", "/srv/benchmarks.json")
)


@app.function(
    image=web_image,
    min_containers=0,
    max_containers=1,  # one limiter sees every caller
    scaledown_window=300,  # a CPU container costs about a cent an hour; staying up keeps the limiter's windows
    timeout=300,
    secrets=[
        modal.Secret.from_name("marc-proxy-key"),  # MARC_PROXY_KEY, shared with the marc-api Worker
        modal.Secret.from_name("marc-grid-key"),  # MARC_GRID_KEY, shared with the Grid orchestrator only
    ],
)
@modal.concurrent(max_inputs=64)
@modal.asgi_app(label="marc-decision-api")
def web():
    """Public entry on a CPU container: /health, /samples, /benchmarks and CORS preflights never wake the GPU.
    Served at https://marc-api.x402layer.cc (the marc/api-proxy Worker) and at its own modal.run URL."""
    gpu = MarcAPI()
    return make_api(
        RateLimiter(),
        lambda req: gpu.decide.remote(req),
        json.loads(Path("/srv/samples.json").read_text()),
        json.loads(Path("/srv/benchmarks.json").read_text()),
        os.environ.get("MARC_PROXY_KEY", ""),
        require_proxy=True,
        chat=lambda messages, temperature, max_tokens: gpu.chat.remote(messages, temperature, max_tokens),
        grid_key=os.environ.get("MARC_GRID_KEY", ""),
    )


@app.function(gpu="H100", volumes=VOLUMES, timeout=3600)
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


@app.function(gpu=GPU, volumes=VOLUMES, timeout=900)
def reference_decisions(requests: list[dict]) -> dict[str, list[str]]:
    """Greedy texts for the API's requests with eval_model.py's vLLM settings (``VLLMBackend``) and no snapshot:
    all requests in one batch as eval_model.py sends them, and one at a time as the API does."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - exists only in the container image
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - exists only in the container image

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    llm = LLM(model=MODEL, revision=MODEL_REVISION, dtype="bfloat16", max_model_len=12288, seed=0,
              enable_prefix_caching=True)
    system = Path("/srv/system_prompt.txt").read_text()
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(r, ensure_ascii=False)}],
            tokenize=False, add_generation_prompt=True,
        )
        for r in requests
    ]
    params = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>"], logprobs=0)
    return {
        "batched": [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=False)],
        "one_at_a_time": [llm.generate([p], params, use_tqdm=False)[0].outputs[0].text for p in prompts],
    }


def _decision(text: str) -> dict | None:
    start = text.find("{")
    try:
        return json.JSONDecoder().raw_decode(text[start:])[0] if start >= 0 else None
    except json.JSONDecodeError:
        return None


@app.local_entrypoint()
def parity(url: str, n: int = 5) -> None:
    """Calls the deployed /decide on the first ``n`` demo samples (keep n within the rate limit) and compares each
    answer with ``reference_decisions``: the choice (decision type and selected services) and the whole JSON. bf16
    greedy decoding can word a rationale differently when the batch differs, so the choice is the check that
    matters."""
    import urllib.request  # noqa: PLC0415

    samples = json.loads((HERE / "samples.json").read_text())[:n]
    live = []
    for s in samples:
        body = json.dumps(s["request"]).encode()
        req = urllib.request.Request(f"{url}/decide", body, {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=300) as resp:
            live.append(json.loads(resp.read()))
        print(f"{s['id']}: {time.time() - t:.2f}s round trip, {live[-1]['latency_s']}s inference")  # noqa: T201
    refs = reference_decisions.remote([_validated(s["request"]) for s in samples])

    def choice(d: dict | None) -> tuple | None:
        return (d.get("decision_type"), d.get("selected_services")) if isinstance(d, dict) else None

    for mode, texts in refs.items():
        wants = [_decision(t) for t in texts]
        same_choice = sum(choice(g["decision"]) == choice(w) for g, w in zip(live, wants, strict=True))
        same_json = sum(g["decision"] == w for g, w in zip(live, wants, strict=True))
        n_rows = len(samples)
        line = f"{mode}: choice identical {same_choice}/{n_rows}, whole JSON identical {same_json}/{n_rows}"
        print(line)  # noqa: T201
        for s, g, w in zip(samples, live, wants, strict=True):
            if choice(g["decision"]) != choice(w):
                print(f"  {s['id']} live={choice(g['decision'])} ref={choice(w)}")  # noqa: T201
