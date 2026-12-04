"""MARC decision API on a Hugging Face Docker Space: GET /health, /samples, /benchmarks; POST /decide.

The same endpoints, model revision, prompt, decoding and rate limits as marc/demo_modal.py, without Modal.
The engine loads in a background thread so /health answers {"ok": false} while the model warms up.
"""

import json
import math
import os
import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from ratelimit import RateLimiter, caller_address

MODEL = "singularity-layer/Singularity-MARC-0.8B"
MODEL_REVISION = "ec819b0ac1deeed535f3aa8f929b0c29d8c12c6f"  # round-3 weights, same pin as demo_modal.py
CORS_ORIGINS = r"https://([a-z0-9-]+\.)*(lovable\.app|lovableproject\.com|lovable\.dev)|http://localhost(:\d+)?"
RATE_PER_MINUTE = 6
GLOBAL_RATE_PER_MINUTE = 60
MAX_TRACKED_CLIENTS = 10_000
# Proxies in front of the app that append to X-Forwarded-For. Confirm from the logged header after deploy.
TRUSTED_PROXY_HOPS = int(os.environ.get("TRUSTED_PROXY_HOPS", "1"))
DECISION_RE = re.compile(r'"decision_type"\s*:\s*"[^"]*"|"selected_services"\s*:\s*\[[^\]]*\]')
HERE = Path(__file__).parent

SYSTEM = (HERE / "system_prompt.txt").read_text()
SAMPLES = json.loads((HERE / "samples.json").read_text())
BENCHMARKS = json.loads((HERE / "benchmarks.json").read_text())
state: dict = {}
engine_lock = threading.Lock()
logged_first_caller = threading.Event()
limiter = RateLimiter(RATE_PER_MINUTE, GLOBAL_RATE_PER_MINUTE, MAX_TRACKED_CLIENTS)


def _load() -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    state["tok"] = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    state["params"] = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>"], logprobs=0)
    state["llm"] = LLM(model=MODEL, revision=MODEL_REVISION, dtype="bfloat16", max_model_len=12288,
                       gpu_memory_utilization=0.85, seed=0)


threading.Thread(target=_load, daemon=True).start()


def _token_confidence(text, token_ids, logprobs, tokenizer):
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


api = FastAPI(title="MARC decision API")
api.add_middleware(CORSMiddleware, allow_origin_regex=CORS_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])


@api.get("/health")
def health() -> dict:
    return {"ok": "llm" in state, "model": MODEL}


@api.get("/samples")
def samples() -> list:
    return SAMPLES


@api.get("/benchmarks")
def benchmarks() -> dict:
    return BENCHMARKS


@api.post("/decide")
def decide(request: dict, http: Request) -> dict:
    if "llm" not in state:
        raise HTTPException(503, "model is waking up, try again in about a minute")
    if len(json.dumps(request)) > 200_000:
        raise HTTPException(413, "request too large")
    try:
        req = _validated(request)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    # Spaces sit behind proxies that append to X-Forwarded-For: take the entry TRUSTED_PROXY_HOPS from the right of
    # all header lines joined, never a client-supplied one. The first call logs the full header to confirm the hop.
    xff = http.headers.getlist("x-forwarded-for")
    caller = caller_address(xff, http.client.host if http.client else None, TRUSTED_PROXY_HOPS)
    if not logged_first_caller.is_set():
        logged_first_caller.set()
        print(f"first caller: x-forwarded-for={xff} client.host={http.client.host if http.client else None} "
              f"hops={TRUSTED_PROXY_HOPS} -> {caller}", flush=True)  # noqa: T201
    refused = limiter.check(caller)
    if refused:
        raise HTTPException(429, refused)
    tok = state["tok"]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(req, ensure_ascii=False)}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    started = time.time()
    with engine_lock:
        gen = state["llm"].generate([prompt], state["params"], use_tqdm=False)[0].outputs[0]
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
        "decision_confidence": _token_confidence(gen.text, gen.token_ids, gen.logprobs, tok),
        "raw": None if decision else gen.text,
        "latency_s": round(time.time() - started, 3),
    }
