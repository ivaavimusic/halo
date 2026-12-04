"""MARC decision API: POST /decide takes a MARC request and returns the model's decision.

Stdlib only, in front of a local llama.cpp server running the GGUF build. CORS is open so a browser app can call it.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
SYSTEM = (HERE / "system_prompt.txt").read_text(encoding="utf-8")
SAMPLES = json.loads((HERE / "samples.json").read_text(encoding="utf-8"))
BENCHMARKS = json.loads((HERE / "benchmarks.json").read_text(encoding="utf-8"))
LLAMA = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080")
MODEL = os.environ.get("MARC_MODEL", "singularity-layer/Singularity-MARC-0.8B")
FIELDS = ("intent", "natural_language_constraints", "structured_constraints", "max_total_budget_usd", "context", "candidates")
DECISION_RE = re.compile(r'"decision_type"\s*:\s*"[^"]*"|"selected_services"\s*:\s*\[[^\]]*\]')
MAX_BODY = 200_000


def _decide(request: dict) -> dict:
    if not isinstance(request.get("intent"), str) or not request["intent"].strip():
        raise ValueError("intent (a non-empty string) is required")
    cands = request.get("candidates")
    if not isinstance(cands, list) or not 2 <= len(cands) <= 10 or not all(isinstance(c, dict) for c in cands):
        raise ValueError("candidates must be a list of 2 to 10 objects")
    if len({c.get("service_id") for c in cands}) != len(cands):
        raise ValueError("every candidate needs a distinct service_id")
    req = {
        "intent": request["intent"],
        "candidates": cands,
        "natural_language_constraints": request.get("natural_language_constraints") or "",
        "structured_constraints": request.get("structured_constraints") or [],
        "max_total_budget_usd": request.get("max_total_budget_usd"),
        "context": request.get("context") or {},
    }
    body = json.dumps(
        {
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(req, ensure_ascii=False)}],
            "temperature": 0,
            "max_tokens": 1024,
            "logprobs": True,
        }
    ).encode()
    started = time.time()
    http = urllib.request.Request(f"{LLAMA}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(http, timeout=600) as resp:
        out = json.loads(resp.read())
    choice = out["choices"][0]
    text = choice["message"].get("content") or ""
    decision, confidence = None, None
    start = text.find("{")
    if start >= 0:
        try:
            decision, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            decision = None
    tokens = (choice.get("logprobs") or {}).get("content") or []
    spans = [(m.start(), m.end()) for m in DECISION_RE.finditer(text)][:2]
    if tokens and spans:
        pos, logp = 0, 0.0
        for t in tokens:
            end = pos + len(t.get("token", ""))
            if any(pos < b and end > a for a, b in spans):
                logp += t["logprob"]
            pos = end
        confidence = round(math.exp(logp), 4)
    return {
        "model": MODEL,
        "decision": decision,
        "decision_confidence": confidence,
        "raw": None if decision else text,
        "latency_s": round(time.time() - started, 2),
        "usage": out.get("usage"),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: object) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802 - http.server's method name
        self._send(204, {})

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/samples"):
            self._send(200, SAMPLES)
        elif self.path.startswith("/benchmarks"):
            self._send(200, BENCHMARKS)
        elif self.path.startswith("/health"):
            try:
                with urllib.request.urlopen(f"{LLAMA}/health", timeout=5) as resp:
                    self._send(200, {"ok": resp.status == 200, "model": MODEL})
            except OSError:
                self._send(503, {"ok": False, "detail": "model is loading"})
        else:
            self._send(200, {"model": MODEL, "endpoints": {"POST /decide": list(FIELDS), "GET /samples": "demo requests", "GET /benchmarks": "evaluation results", "GET /health": "readiness"}})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/decide"):
            self._send(404, {"error": "POST /decide"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._send(413 if length > MAX_BODY else 400, {"error": f"body must be 1..{MAX_BODY} bytes of JSON"})
            return
        try:
            self._send(200, _decide(json.loads(self.rfile.read(length))))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})
        except OSError as exc:
            self._send(503, {"error": f"model unavailable: {exc}"})


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()
