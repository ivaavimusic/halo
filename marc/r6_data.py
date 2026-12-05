"""Round 6 data: template-built "capability gap" pairs in the real-ask shape ($0, no labelling calls).

Asked for ~1,000 pairs; after a hand audit of the abstain rows only ~140 clean pairs (278 rows) survive at seed 6.
Short directory listings leave most features unstated, so "not in the listing" is only a safe abstain label for
specific capabilities from areas where no listing states them (see SAFE / SAME_AREA_OK and the audit notes there).

    python3 -m marc.r6_data --train-dir <MARC-train snapshot> --heldout <heldout_marc.jsonl> --pairs 500 \
        --avoid <realworld.jsonl> --avoid <holdout realworld.jsonl> --out <dir>

Every pair is one ask for a feature, shown twice with the same candidates except one:
  none fits   -> no candidate's listing states the feature              (gold: abstain)
  one fits    -> the closest candidate is swapped for one that states it (gold: single, that service)
Differences from round 5a's near-miss rows (which made the model pick too readily on real asks):
  - nothing else changes in the training mix: round 3's three configs are replayed unchanged, once, from base;
    no reshuffled second pass and no sparse rewrites of existing rows, so the only new "sparse" rows are these
    pairs, exactly half abstain;
  - the ask is in the real-ask shape (context {}, no structured limits, no budget) and in half the rows the
    requirement is only in the intent (natural_language_constraints empty), as in 34% of the real asks;
  - two thirds of the pairs use distractors from OTHER areas that still look related (shared words with the ask),
    as in the real misses (AlloyDB for an ArangoDB ask, speech-to-text models for a phone-dialling ask); one third
    use same-area near misses;
  - only features a listing would state if it had them (SAFE); generic ones that are often true but unstated (REST
    API, Android app, free tier, SSO, Postgres, ...) are excluded so "not in the listing" never teaches a false
    abstain (the DigitalOcean-has-SSH kind of give-up);
  - 2 to 9 candidates, so 10-candidate lists (17% of real asks, 0.2% of train) appear.
Services come from real catalog listings seen in MARC-train rows only (r5_data.build_pool), so eval brands never
appear. Every row passes the deterministic scenario validator. Ids marc-r6gap-*.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import re
from pathlib import Path

from marc.r5_data import CATEGORY_SKIP, FEATURES, _dump, _has, _lacks, _read, _tokens, build_pool, validate

SEED = 6
# Only features a listing would state if it had them. Generic ones (REST API, SDK, webhooks, Android app, free tier,
# Postgres, SSO, ...) are often true but unstated, so "not in the listing" would teach a false abstain (the
# DigitalOcean-has-SSH kind of give-up). Hand-picked from round 5's FEATURES.
SAFE = {"translation", "image generation", "solana", "usdc", "stablecoin",
        "weather", "maps", "ocr", "sentiment", "payroll", "shipping", "e-signature", "kanban", "ticketing",
        "inventory", "crawl", "scrap", "hipaa", "graphql", "knowledge base"}
# dropped after hand audit: self-hosted / on-premise / offline (local MCP listings mark it with an emoji, not words),
# open source (CLI tools rarely say so), summarization (any LLM can do it), and the messaging/marketing features
# (SMS, WhatsApp, voice, email marketing, booking, appointments, time tracking, quizzes, surveys, landing pages,
# live chat, chatbots, transcription, speech-to-text, GPU compute): all-in-one marketing and CRM suites often have them without their short listing saying so
# in the same area these are often supported without being listed (multi-chain crypto APIs, CRMs with chat)
NOT_SAME_AREA = {"solana", "usdc", "stablecoin", "live chat", "chatbot", "whatsapp", "summariz", "knowledge base",
                 "crawl", "scrap", "open-source", "open source", "time tracking"}
# same-area near misses only where a listing that has the feature practically always names it (audited by hand:
# SMS, ticketing, booking, inventory, transcription (meeting assistants), GraphQL (block explorers) ... are often
# supported but unlisted in short directory blurbs, which would teach false abstains)
SAME_AREA_OK = {"image generation", "ocr", "weather", "maps", "e-signature", "payroll"}
GENERIC_CATS = {"mcp", "aggregators", "business", "development", "developer tools", "utilities", "cloud platforms",
                "automation & integrations", "productivity", "art & culture", "ai agents"}

INTENTS = [
    "Which service can I use for {f}?",
    "Ask HN: Is there a {cat} service with {f}?",
    "I need {f} for a side project. What should I use?",
    "The author is asking which {cat} service to use, and it has to offer {f}.",
    "Looking for a {cat} tool that does {f}; what do people use these days?",
    "Any recommendations for a {cat} option with {f}?",
    "We are migrating off our current vendor and need something with {f}. Suggestions?",
    "Find a {cat} service that provides {f} for a small startup.",
    "What is a good choice for {f} in {cat}?",
    "The poster wants a service that gives them {f}.",
]
NL = ["Must support {f}.", "{F} is a hard requirement.", "Has to provide {f}.", "{F} is required."]


def _cats(c: dict) -> list[str]:
    return [k for k in c.get("categories") or [] if k.lower() not in CATEGORY_SKIP and k.lower() not in GENERIC_CATS
            and "_" not in k and k[:1].isupper()]


def _gold(dt: str, cands: list[dict], f: str, pick: dict | None, closest: dict) -> dict:
    rejected = []
    for c in cands:
        if pick is not None and c["service_id"] == pick["service_id"]:
            continue
        area = (_cats(c) or ["a different area"])[0]
        if c["service_id"] == closest["service_id"]:
            reason = f"Closest candidate ({area}), but nothing in its listing provides {f}, which the ask needs."
        else:
            reason = f"A {area} service; its listing does not provide {f}, which the ask needs."
        rejected.append({"service_id": c["service_id"], "reason": reason})
    if dt == "abstain":
        return {"decision_type": "abstain", "selected_services": [], "rejected_services": rejected, "workflow_steps": [],
                "confidence": 0.8,
                "abstention": {"abstained": True, "reason_code": "missing_required_capability",
                               "unmet_constraints": [f"must provide {f}"], "clarification_needed": None},
                "evidence_refs": [], "preference_tradeoffs": [],
                "rationale": f"The ask needs {f}. No candidate provides it: {closest['name']} is the closest, but its "
                             f"listing covers something else, and a capability a listing does not state cannot be "
                             f"assumed. Nothing fits."}
    return {"decision_type": "single", "selected_services": [pick["service_id"]], "rejected_services": rejected,
            "workflow_steps": [], "confidence": 0.86,
            "abstention": {"abstained": False, "reason_code": "", "unmet_constraints": [], "clarification_needed": None},
            "evidence_refs": [], "preference_tradeoffs": [],
            "rationale": f"The ask needs {f}. {pick['name']} states it in its listing and nothing in the ask rules it "
                         f"out, so it fits; the other candidates do not provide {f}."}


def _rows(style, cat, phrase, holder, others, closest, rng, system_prompt, idx) -> list[dict] | None:
    f = FEATURES[phrase]
    intent = rng.choice(INTENTS).format(cat=cat.lower(), f=f)
    intent = re.sub(r"\ba ([aeiou])", r"an \1", intent)
    nl = "" if idx % 2 == 0 else rng.choice(NL).format(f=f, F=f[:1].upper() + f[1:])
    # the requirement lives in the intent when NL is empty (the validator only accepts NL hard constraints with NL text)
    hard = [{"key": "description", "op": "contains", "value": phrase, "enforcement": "hard"}] if nl else []
    meta = {"nl_hard_constraints": hard, "judgment_exclusions": [], "required_capabilities": [] if nl else [phrase], "clarification": None,
            "why_not_naive": f"{closest['name']} looks related but does not provide {f}.",
            "seed_service_ids": [c["service_id"] for c in others] + [holder["service_id"]]}
    out = []
    for dt in ("abstain", "single"):
        cands = [copy.deepcopy(c) for c in others]
        pick = None
        if dt == "single":
            i = next(j for j, c in enumerate(cands) if c["service_id"] == closest["service_id"])
            cands[i] = copy.deepcopy(holder)
            pick = cands[i]
        rng.shuffle(cands)
        if len({c["service_id"] for c in cands}) != len(cands):
            return None
        req = {"intent": intent, "natural_language_constraints": nl, "structured_constraints": [],
               "max_total_budget_usd": None, "context": {}, "candidates": cands}
        gold = _gold(dt, cands, f, pick, closest)
        row = {"id": f"marc-r6gap-{idx:04d}-{dt}", "kind": "marc", "scenario_type": f"capability_gap_{style}_{dt}",
               "decision_type": dt, "topology": None,
               "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": _dump(req)},
                            {"role": "assistant", "content": _dump(gold)}],
               "request_json": _dump(req), "expected_decision_json": _dump(gold), "label_meta_json": _dump(meta),
               "provenance_json": _dump({"builder": "marc/r6_data.py", "style": style, "category": cat,
                                         "feature": phrase, "closest": closest["service_id"],
                                         "holder": holder["service_id"]}),
               "license": "apache-2.0", "source": "MARC (Singularity Layer): templated capability-gap pair, code-validated"}
        if validate(row):
            return None
        out.append(row)
    return out


def build_pairs(pool: dict[str, dict], n_pairs: int, rng: random.Random, system_prompt: str) -> list[dict]:
    services = sorted(pool.values(), key=lambda c: c["name"])
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for c in services:
        for k in _cats(c):
            by_cat[k].append(c)
    options = []
    for _ in range(2):  # each (feature, holder) may come up twice: once per distractor style
        for phrase in sorted(SAFE):
            for h in services:
                if _has(h, phrase) and _cats(h):
                    options.append((phrase, h))
    # categories in which at least one listing states the feature: a service from such a category may well have it
    # without saying so, so "other area" distractors come only from categories where no listing states it
    feat_cats: dict[str, set[str]] = collections.defaultdict(set)
    for phrase in SAFE:
        for h in services:
            if _has(h, phrase):
                feat_cats[phrase] |= set(_cats(h)) | set(h.get("categories") or [])
    rng.shuffle(options)
    out: list[dict] = []
    used_feat, used_holder = collections.Counter(), collections.Counter()
    feat_cap = max(30, 3 * n_pairs // len(SAFE))
    for phrase, holder in options:
        if len(out) >= 2 * n_pairs:
            break
        if used_feat[phrase] >= feat_cap or used_holder[holder["name"]] >= 2:
            continue
        idx = len(out) // 2
        style = "same_area" if idx % 3 == 0 and phrase in SAME_AREA_OK else "other_area"
        cat = rng.choice(_cats(holder))
        ht = _tokens(holder)
        if style == "same_area":
            lackers = [c for c in by_cat.get(cat, []) if c["name"] != holder["name"] and _lacks(c, phrase)]
            if len(lackers) < 2:
                continue
        else:  # services from areas where no listing states the feature; the most word-similar becomes "closest"
            lackers = [c for c in services if c["name"] != holder["name"] and c.get("categories")
                       and not (set(c.get("categories") or []) & feat_cats[phrase])
                       and _lacks(c, phrase) and len(_tokens(c) & ht) >= 1]
            if len(lackers) < 2:
                continue
        k = min(len(lackers), rng.randint(2, 10))
        ranked = sorted(lackers, key=lambda c: (-len(_tokens(c) & ht), c["name"]))
        closest = ranked[0]
        pool_rest = ranked[1:max(k * 3, 12)]
        others = [closest] + rng.sample(pool_rest, min(k - 1, len(pool_rest)))
        rows = _rows(style, cat, phrase, holder, others, closest, rng, system_prompt, idx)
        if rows:
            out += rows
            used_feat[phrase] += 1
            used_holder[holder["name"]] += 1
    return out


def _grams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--avoid", type=Path, action="append", default=[], help="real-ask / eval JSONL never to overlap")
    ap.add_argument("--pairs", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(SEED)
    held = {r["id"] for r in _read(a.heldout)}
    default = [r for r in _read(a.train_dir / "data" / "train.jsonl") if r["id"] not in held]
    marc = [r for r in default if r["kind"] == "marc"]
    pool = build_pool(marc)
    rows = build_pairs(pool, a.pairs, rng, marc[0]["messages"][0]["content"])
    # overlap checks: no avoided ask (53 real asks, holdout, eval) shares an 8-gram intent or a service name set
    avoid_grams, avoid_sets = set(), set()
    for p in a.avoid:
        for r in _read(p):
            q = json.loads(r["request_json"])
            avoid_grams |= _grams(q["intent"])
            avoid_sets.add(frozenset(c["name"] for c in q["candidates"]))
    dropped = set()
    for r in rows:
        q = json.loads(r["request_json"])
        if _grams(q["intent"]) & avoid_grams or frozenset(c["name"] for c in q["candidates"]) in avoid_sets:
            dropped.add(r["id"].rsplit("-", 1)[0])
    rows = [r for r in rows if r["id"].rsplit("-", 1)[0] not in dropped]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "capability_gap_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    req = [json.loads(r["request_json"]) for r in rows]
    report = {"rows": len(rows), "modes": dict(collections.Counter(r["decision_type"] for r in rows)),
              "styles": dict(collections.Counter(json.loads(r["provenance_json"])["style"] for r in rows)),
              "features": len({json.loads(r["provenance_json"])["feature"] for r in rows}),
              "holders": len({json.loads(r["provenance_json"])["holder"] for r in rows}),
              "empty_nl": sum(1 for q in req if not q["natural_language_constraints"]),
              "candidates_hist": dict(sorted(collections.Counter(len(q["candidates"]) for q in req).items())),
              "pairs_dropped_for_overlap": len(dropped), "pool_services": len(pool), "seed": SEED}
    (a.out / "r6_data_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
