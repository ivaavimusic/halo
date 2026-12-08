"""Adds a gold answer and real answers from other models to each demo sample, for the demo app's comparison view.

    set -a && . ./.env && set +a
    python3 -m marc.demo_compare --out-dir ~/wt/marc-compare --cap-usd 1.0

For every sample in ``marc/demo/samples.json`` it records ``expected`` (the gold decision below, checked by code), one
live answer each from Jev (TypeSafe, typed payload as in ``marc.systemone_baseline``), GPT-6.1-Terra and Claude
Sonnet 5.5 (OpenRouter, the frontier comparison's settings: system prompt plus schema hint, temperature 0, reasoning
effort low), and MARC itself through the public API. ``correct`` is exact match by ``marc.model_scoring.score``
(mode, services and workflow edges, and no hard-constraint violation). Keys come from the environment and are never
written out. Raw responses go to ``--out-dir``, outside the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from marc.llm_clients import SpendLedger, chat
from marc.model_scoring import SCHEMA_HINT, _to_decision, hard_violation, parse_decision, score
from marc.systemone_baseline import API as SYSTEMONE_API
from marc.systemone_baseline import answers_from_systemone
from marc.typed_decisions import typed_payload

HERE = Path(__file__).parent / "demo"
MARC_API = "https://marc-api.x402layer.cc"
MARC_USD_PER_HOUR = 0.81  # L4 $0.74 plus CPU and memory, as Modal billed the 2026-12-08 runs
JEV_USD_PER_M_INPUT = 0.042  # docs.typesafe.ai/models; output tokens are free
OPENROUTER = [("GPT-6.1-Terra", "openai/gpt-6.1-terra"), ("Claude Sonnet 5.5", "anthropic/claude-sonnet-5.5")]

# Gold decisions. The samples were written as scenarios without labels, so these are labelled by hand from each
# request's hard constraints and evidence, then checked by code in ``main`` (every pick passes ``hard_violation``;
# the abstain row has no candidate that meets its structured constraint).
GOLD = {
    "demo-9563205b": {  # CRM <= $20 per user per month, OAuth or API key
        "decision_type": "single",
        "selected_services": ["svc_fc4847"],
        "why": "Close is the only sales CRM in the set and lists $9 per user a month. Odoo ($24 per user) breaks the "
        "budget; Dubsado, 17hats and NationBuilder fit the price but are freelancer or nonprofit tools.",
    },
    "demo-b781d25e": {  # SMS one-time codes, pay per message, no monthly plan
        "decision_type": "single",
        "selected_services": ["svc_e3c240"],
        "why": "Twilio's REST API is the only candidate priced per message ($0.0079) with a verify capability; EZ "
        "Texting is a monthly plan and the Zapier Twilio connector states no per-message pricing.",
    },
    "demo-3e39578a": {  # live web search, per call or credit, free tier
        "decision_type": "single",
        "selected_services": ["svc_714ee0"],
        "why": "Tavily is the only search API, priced per search credit with a free tier; Apify scrapes and Upstash is "
        "a Redis database.",
    },
    "demo-7bb451fb": {  # recurring subscription billing, no hard constraints
        "decision_type": "single",
        "selected_services": ["svc_c59f49"],
        "why": "Chargebee is a subscription billing product; Fundraise Up takes donations and WeTravel takes travel "
        "payments. Nothing in the request is a hard constraint, so a fitting candidate is picked.",
    },
    "demo-0f1d2642": {  # call tracker -> CRM -> SMS
        "decision_type": "workflow",
        "selected_services": ["svc_21dc98", "svc_fc4847", "svc_e3c240"],
        "workflow_steps": [
            {"step_id": "s1", "service_id": "svc_21dc98", "depends_on": []},
            {"step_id": "s2", "service_id": "svc_fc4847", "depends_on": ["s1"]},
            {"step_id": "s3", "service_id": "svc_e3c240", "depends_on": ["s2"]},
        ],
        "why": "CallRail gives the caller's details, Close (the sales CRM) stores the lead, then Twilio sends the SMS: "
        "the only SMS sender, and its account SID and token are API credentials.",
    },
    "demo-0bb5b5a2": {  # HIPAA BAA required, structured hard constraint
        "decision_type": "abstain",
        "selected_services": [],
        "why": "No candidate states it signs a HIPAA BAA, so the hard constraint cannot be verified for any of them.",
    },
    "demo-a53adb17": {  # online booking, business type unknown
        "decision_type": "clarify",
        "selected_services": [],
        "why": "FareHarbor books tours and activities, Skedda books rooms and spaces: the answer depends on what the "
        "business rents out, which the request leaves out.",
    },
}


def validated(request: dict) -> dict:
    """The request as the API forwards it (same keys, same order as ``demo_modal._validated``)."""
    return {
        "intent": request["intent"],
        "candidates": request["candidates"],
        "natural_language_constraints": request.get("natural_language_constraints") or "",
        "structured_constraints": request.get("structured_constraints") or [],
        "max_total_budget_usd": request.get("max_total_budget_usd"),
        "context": request.get("context") or {},
    }


def scoring_row(sample: dict) -> dict:
    gold = {k: v for k, v in GOLD[sample["id"]].items() if k != "why"}
    return {
        "id": sample["id"],
        "request_json": json.dumps(validated(sample["request"]), ensure_ascii=False),
        "expected_decision_json": json.dumps(gold),
        "label_meta_json": "{}",
    }


def is_correct(row: dict, text: str) -> bool:
    return score([row], {row["id"]: text})["exact_match"] == 1.0


def post_json(url: str, body: dict, headers: dict, timeout: int = 120) -> tuple[dict, float]:
    # The x402layer.cc zone refuses Python's default User-Agent with a 403, so name the client.
    base = {"Content-Type": "application/json", "User-Agent": "marc-demo-compare/1.0"}
    req = urllib.request.Request(url, json.dumps(body).encode(), {**base, **headers})
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read()), round(time.time() - started, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cap-usd", type=float, default=1.0)
    args = parser.parse_args()
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    samples = json.loads((HERE / "samples.json").read_text())
    system = (HERE / "system_prompt.txt").read_text()
    ledger = SpendLedger(out / "spend.jsonl", {"openrouter": args.cap_usd})
    raw = []

    for sample in samples:
        row = scoring_row(sample)
        gold = _to_decision(json.loads(row["expected_decision_json"]))
        if gold.decision_type in ("single", "workflow"):
            assert not hard_violation(row, gold), f"gold for {sample['id']} breaks a hard constraint"
        req = validated(sample["request"])
        compare = []

        # Jev: the typed payload every typed-decision model gets; it answers a mode and one service.
        jev, latency = post_json(
            SYSTEMONE_API,
            {"model": "jev-latest", **typed_payload(row)},
            {"Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}", "User-Agent": "marc-eval/1.0"},
        )
        ans = answers_from_systemone(jev)
        decision = {
            "decision_type": ans["decision"],
            "selected_services": [ans["service"]] if ans["decision"] == "single" and ans["service"] else [],
            "confidence": ans["confidence"],
        }
        usage = jev.get("usage") or {}
        compare.append({
            "model": f"Jev ({jev.get('model', 'jev-latest')})",
            "decision": decision,
            "correct": is_correct(row, json.dumps(decision)),
            "latency_s": latency,
            "usd_per_call": round(int(usage.get("input_tokens") or 0) * JEV_USD_PER_M_INPUT / 1e6, 6),
        })
        raw.append({"id": sample["id"], "model": "jev", "response": jev})

        for label, model in OPENROUTER:
            messages = [{"role": "system", "content": system + SCHEMA_HINT},
                        {"role": "user", "content": json.dumps(req, ensure_ascii=False)}]
            started = time.time()
            text, usage = chat("openrouter", model, messages, ledger, max_tokens=4096, temperature=0.0,
                               json_mode=False, tag="marc-demo-compare", timeout=240,
                               extra={"reasoning": {"effort": "low"}, "usage": {"include": True}})
            latency = round(time.time() - started, 3)
            cost = usage.get("cost")
            if cost is None:
                cost = ledger.record("openrouter", model, usage, "price-list-estimate")
            compare.append({
                "model": label,
                "decision": parse_decision(text),
                "correct": is_correct(row, text),
                "latency_s": latency,
                "usd_per_call": round(float(cost), 6),
            })
            raw.append({"id": sample["id"], "model": model, "text": text, "usage": usage})

        # MARC through the public API (6 decisions a minute per caller, so the calls are spaced out).
        marc, latency = post_json(f"{MARC_API}/decide", sample["request"], {}, timeout=300)
        raw.append({"id": sample["id"], "model": "marc", "response": marc})
        sample["expected"] = dict(GOLD[sample["id"]])
        sample["compare"] = compare
        sample["marc_reference"] = {
            "usd_per_call": round(marc["latency_s"] * MARC_USD_PER_HOUR / 3600, 6),
            "basis": f"warm inference time on one Modal L4 at ${MARC_USD_PER_HOUR}/hour",
            "latency_s": marc["latency_s"],
            "decision": marc["decision"],
            "correct": is_correct(row, json.dumps(marc["decision"])) if marc["decision"] else False,
        }
        print(sample["id"], "MARC", sample["marc_reference"]["correct"],  # noqa: T201
              *[(c["model"], c["correct"], c["latency_s"], c["usd_per_call"]) for c in compare])
        time.sleep(11)

    (out / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    (HERE / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ledger.summary()))  # noqa: T201


if __name__ == "__main__":
    main()
