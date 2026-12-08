"""Builds the demo app's samples with a gold answer and real answers from other models, for its comparison view.

    set -a && . ./.env && set +a
    python3 -m marc.demo_compare --eval-file <MARC-eval-unseen test.jsonl> --out-dir ~/wt/marc-compare   # served set
    python3 -m marc.demo_compare --realworld --out-dir ~/wt/marc-compare                               # old 7, not served

The served set (``marc/demo/samples.json``) is a showcase, not a random sample: rows of MARC-eval-unseen (revision
``EVAL_REVISION``) that saved full-set outputs showed MARC getting right while Jev, GPT-6.1-Terra or Claude Sonnet 5.5
missed (``SHOWCASE_CANDIDATES``, plain-language rows only). Every candidate is re-asked live to all four models, and
``pick_showcase`` keeps, per decision type, the two where MARC is exactly right live and the most others are wrong.
Each sample is marked ``showcase: true``; the overall scores are in ``benchmarks.json`` under ``overall``. Answers are
recorded as returned. ``expected`` is the eval row's gold label. ``--realworld`` re-runs the seven hand-written
real-catalog samples (``samples_realworld.json``, gold below).

For every sample it records ``expected``, one live answer each from Jev (TypeSafe, typed payload as in
``marc.systemone_baseline``), GPT-6.1-Terra and Claude Sonnet 5.5 (OpenRouter, the frontier comparison's settings:
system prompt plus schema hint, temperature 0, reasoning effort low), and MARC itself through the public API.
``correct`` is exact match by ``marc.model_scoring.score`` (mode, services and workflow edges, and no hard-constraint
violation). Keys come from the environment and are never written out. Raw responses go to ``--out-dir``.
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

EVAL_DATASET = "singularity-layer/MARC-eval-unseen"
EVAL_REVISION = "7ac95681088a1e46c469767b12133a29c1342508"
# Candidates for the showcase, by gold decision type, with plain titles for the app. Chosen from saved full-set outputs
# (MARC r3 seed 0 on all 1,000 rows; Jev on all 1,000; Sonnet on the 150-row frontier sample; GPT on its 120-row
# sample) where MARC was right and at least one other model wrong, skipping rows a general reader would not follow.
SHOWCASE_CANDIDATES = {
    "single": {
        "marc-db955044252b4ae9": "Email sequences and sales funnels for a new shop",
        "marc-b841f1b09aa7b94e": "Text EU customers with compliance guarantees",
        "marc-b3e3c28af42bca31": "A meeting note-taker without a credit card",
        "marc-ef18bdf6026eb61e": "A webinar platform for 1,000 attendees",
        "marc-77d4166d45651cff": "Take card payments for a SaaS product",
    },
    "workflow": {
        "marc-fcd791dd3830c350": "Research a library, pay its licence, write a summary",
        "marc-294665b4006b8bf0": "Report on a social media campaign",
        "marc-e0f0bca2dbddfe38": "Payments with fraud checks and currency conversion",
        "marc-b0483f9ce971d0d0": "Onboard a new customer: identity check and invoice",
        "marc-8bb3abba57738ecf": "Send a cat picture newsletter and log it",
    },
    "abstain": {
        "marc-4a9dc2a1e2a70954": "Gather tasks into an EU-only vault",
        "marc-43d1ff6f0ef9a733": "Forms into the CRM in under 50 ms",
        "marc-ced16595cebf23b2": "A daily marketing report with a dog photo",
        "marc-9ff79d934f869c51": "Month-end close from Xero, data kept in the EU",
    },
    "clarify": {
        "marc-686fb8e480d8cedc": "A newsletter tool that works with our CRM",
        "marc-ec158b8f4b440b56": "Push web-form leads into our CRM",
        "marc-251a5ec46263fae3": "Quotes and invoices with our payment method",
        "marc-37df2a94def9769b": "Production payments, reliable but affordable",
    },
}
SHOWCASE_PER_TYPE = 2

# Gold decisions for the hand-written real-catalog samples (samples_realworld.json). Those samples were written as scenarios without labels, so these are labelled by hand from each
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


def showcase_candidates(eval_file: Path) -> tuple[list[dict], dict[str, dict]]:
    """Every showcase candidate as a sample, and the eval rows (gold label and checker metadata) by id."""
    rows = {}
    for line in eval_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    samples = []
    for decision_type, titled in SHOWCASE_CANDIDATES.items():
        for rid, title in titled.items():
            r = rows[rid]
            assert r["decision_type"] == decision_type, rid
            samples.append({
                "id": rid,
                "title": title,
                "scenario": decision_type,
                "sources": {},
                "request": json.loads(r["request_json"]),
                "showcase": True,
                "selection": (
                    "Chosen to show a case MARC gets exactly right and at least one other model misses; not a random "
                    f"sample. Overall scores: benchmarks.json, overall. Source row: {EVAL_DATASET}@{EVAL_REVISION[:8]} "
                    f"test {rid}."
                ),
            })
    return samples, rows


def pick_showcase(samples: list[dict]) -> list[dict]:
    """Per decision type, the samples where MARC is exactly right live and others are wrong, most wrong first."""
    picked = []
    for decision_type in SHOWCASE_CANDIDATES:
        ok = [s for s in samples if s["scenario"] == decision_type and s["marc_reference"]["correct"]
              and any(not c["correct"] for c in s["compare"])]
        ok.sort(key=lambda s: -sum(not c["correct"] for c in s["compare"]))  # stable: candidate order breaks ties
        picked += ok[:SHOWCASE_PER_TYPE]
    return picked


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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--eval-file", help="MARC-eval-unseen test.jsonl at EVAL_REVISION: build the served showcase")
    group.add_argument("--realworld", action="store_true", help="re-run the hand-written samples_realworld.json")
    args = parser.parse_args()
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_file:
        samples, eval_rows = showcase_candidates(Path(args.eval_file).expanduser())
        target = HERE / "samples.json"
    else:
        samples, eval_rows = json.loads((HERE / "samples_realworld.json").read_text()), {}
        target = HERE / "samples_realworld.json"
    system = (HERE / "system_prompt.txt").read_text()
    ledger = SpendLedger(out / "spend.jsonl", {"openrouter": args.cap_usd})
    raw = []

    for sample in samples:
        row = eval_rows.get(sample["id"]) or scoring_row(sample)
        gold = _to_decision(json.loads(row["expected_decision_json"]))
        if not eval_rows and gold.decision_type in ("single", "workflow"):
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
        sample["expected"] = json.loads(row["expected_decision_json"]) if eval_rows else dict(GOLD[sample["id"]])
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
    if eval_rows:
        (out / "candidates.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1))
        samples = pick_showcase(samples)
        print("picked", [s["id"] for s in samples])  # noqa: T201
    target.write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ledger.summary()))  # noqa: T201


if __name__ == "__main__":
    main()
