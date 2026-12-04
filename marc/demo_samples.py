"""Demo scenarios built only from real catalog services, for the MARC demo app.

    python3 -m marc.demo_samples --catalog data/catalog/enriched_catalog.jsonl --out marc/demo_space/samples.json

Every candidate is a real catalog entry, trimmed by the same ``compact_candidate`` the training scenarios used: its
name, provider, protocol, capabilities, auth, and the grounded evidence gathered for it (listed prices, review scores
with platform and date). Only the service id is replaced by an opaque id, as in MARC's training rows. Each sample also
carries the evidence's source links (docs, pricing page, review pages, status page) for the app to show. The requests and constraints are written here and refer only to
fields the candidates carry. There is no reference answer: the app shows the model's live decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from marc.scenario_gen import compact_candidate

SCENARIOS = [
    {
        "title": "Pick a CRM for a three-person sales team",
        "scenario": "single",
        "intent": "Push leads captured on our website form into a CRM that a three-person sales team will use.",
        "natural_language_constraints": "Keep the CRM at or under $20 per user per month. It must connect with OAuth or an API key.",
        "structured_constraints": [],
        "context": {"team_size": 3, "region": "us"},
        "services": ["zapier_da38860cb875", "zapier_2269658f8a07", "zapier_c33f8ba5d050", "zapier_45f6c013dbc0", "zapier_7967d805240a"],
    },
    {
        "title": "Send login codes by SMS, pay per message",
        "scenario": "single",
        "intent": "Send one-time login codes to our users by SMS.",
        "natural_language_constraints": "We pay per message sent and do not want a monthly plan.",
        "structured_constraints": [],
        "context": {"monthly_volume": "about 5,000 messages", "region": "us"},
        "services": ["comm_twilio", "zapier_420826ad3557", "zapier_e92733a3feab"],
    },
    {
        "title": "Live web search for an AI agent",
        "scenario": "single",
        "intent": "Give our AI agent real-time web search results it can cite, called once per user question.",
        "natural_language_constraints": "Priced per call or per credit, with a free tier we can start on.",
        "structured_constraints": [],
        "context": {"monthly_volume": "low", "region": "global"},
        "services": ["saas_tavily", "zapier_bff82ac66703", "saas_upstash"],
    },
    {
        "title": "Subscription billing for a SaaS product",
        "scenario": "single",
        "intent": "Run recurring subscription billing for our SaaS plans: monthly and annual plans, upgrades and dunning.",
        "natural_language_constraints": "",
        "structured_constraints": [],
        "context": {"region": "us"},
        "services": ["zapier_c77bad71b605", "zapier_0a1b064dcb37", "zapier_e99eae68a1bc"],
    },
    {
        "title": "After a sales call: log the lead, then text the caller",
        "scenario": "workflow",
        "intent": (
            "When a tracked inbound sales call ends, take the caller's details from the call tracker, create the lead "
            "in our CRM, then send the caller a follow-up SMS."
        ),
        "natural_language_constraints": "Every tool must connect with OAuth or an API key.",
        "structured_constraints": [],
        "context": {"region": "us"},
        "services": ["zapier_6a037bd89701", "zapier_da38860cb875", "comm_twilio", "zapier_004af6ead01d", "zapier_45f6c013dbc0"],
    },
    {
        "title": "Patient intake forms with a HIPAA BAA",
        "scenario": "abstain",
        "intent": "Collect and store patient intake forms for a small clinic.",
        "natural_language_constraints": "The vendor must sign a HIPAA Business Associate Agreement.",
        "structured_constraints": [
            {"key": "attributes.hipaa_baa", "op": "eq", "value": True, "enforcement": "hard", "weight": 1.0,
             "description": "vendor signs a HIPAA BAA"}
        ],
        "context": {"region": "us"},
        "services": ["zapier_c33f8ba5d050", "zapier_45f6c013dbc0", "zapier_004af6ead01d"],
    },
    {
        "title": "Add online booking to our business",
        "scenario": "clarify",
        "intent": "Add online booking to our website so customers can reserve with us.",
        "natural_language_constraints": "",
        "structured_constraints": [],
        "context": {"region": "us"},
        "services": ["zapier_361742f72fbe", "zapier_d6fb4efa29e7"],
    },
]


def opaque_id(service_id: str) -> str:
    return "svc_" + hashlib.sha256(service_id.encode()).hexdigest()[:6]


def _sources(row: dict) -> dict:
    """The public links behind a service's evidence, each as found in the catalog."""
    ev = (row.get("real_world_profile") or {}).get("evidence") or {}
    status = ev.get("status_page")
    return {
        "docs": ev.get("docs_url") or row.get("endpoint_or_command"),
        "pricing": (ev.get("pricing") or {}).get("source_url"),
        "reviews": [r.get("url") for r in ev.get("reviews") or [] if r.get("url")],
        "status_page": status.get("page_url") if isinstance(status, dict) else status,
        "observed_at": ev.get("observed_at"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    catalog = {}
    for line in Path(args.catalog).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        catalog[row["service_id"]] = row
    samples = []
    for sc in SCENARIOS:
        candidates, sources = [], {}
        for sid in sc["services"]:
            entry = compact_candidate(catalog[sid])
            entry["service_id"] = opaque_id(sid)
            candidates.append(entry)
            sources[entry["service_id"]] = _sources(catalog[sid])
        samples.append(
            {
                "id": "demo-" + hashlib.sha256(sc["title"].encode()).hexdigest()[:8],
                "title": sc["title"],
                "scenario": sc["scenario"],
                "sources": sources,
                "request": {
                    "intent": sc["intent"],
                    "natural_language_constraints": sc["natural_language_constraints"],
                    "structured_constraints": sc["structured_constraints"],
                    "max_total_budget_usd": None,
                    "context": sc["context"],
                    "candidates": candidates,
                },
            }
        )
    Path(args.out).write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(samples)} scenarios, {sum(len(s['request']['candidates']) for s in samples)} real candidates")  # noqa: T201


if __name__ == "__main__":
    main()
