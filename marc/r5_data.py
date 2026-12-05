"""Round-5a training set ``r5_mix``: round 3's rows twice, the second pass reshuffled, sparse and near-miss.

    python -m marc.r5_data --train-dir data/hf/MARC-train --heldout <round-1 held-out MARC rows .jsonl> \
        --avoid <MARC-eval-unseen .jsonl> --avoid <real-world .jsonl> --out <dir>

Trained from base for ONE epoch, so the token budget matches round 3 (two epochs over the same rows).

- Pass A: round 3's rows unchanged: MARC-train ``default`` (MARC decisions, tool-decision warm-up, general
  instruction), ``typed_decisions`` and ``warmup_tool_decision_extra``.
- Pass B: the same rows again. Every MARC row (all four modes) has its candidates in a new order
  (``model_scoring.permuted_row``, fixed seed), with the gold ``rejected_services`` reordered to follow it. The
  decision names services by id, so the label does not change; this is checked row by row.
- Sparse rewrites: up to 10% of pass-B MARC rows, the same share for every mode, become ``context: {}`` and ``structured_constraints: []`` (real
  asks look like this). A row qualifies only when every hard structured constraint is also stated in the
  natural-language constraints (``label_meta.nl_hard_constraints``), its context holds only the four routine keys,
  and the gold's reasons and rationale never lean on a context fact the request text does not repeat. The
  deterministic validator re-checks the unchanged gold on the rewritten request; a row that fails keeps its
  non-sparse form (never relabelled).
- Near-miss pairs (``--pairs``, default 250): from real catalog services seen in train rows only (the
  ``seed_service_ids``), an ask for a feature F within one category. ``abstain``: no candidate lists F, the
  closest candidate shares the category and most tags but lacks F. ``single``: the same ask and candidates with the
  closest one swapped for a same-category service that lists F, the only one. Sparse form (no context, no structured
  constraints). They replace pass-B MARC rows of the same modes (250 single, 250 abstain), so the mode mix of pass
  B stays exactly round 3's.
- The 192 MARC rows Halo held out of round 1's ``default`` (the held-out dev split) are excluded from both passes by
  id: one merged file changes Halo's 2% split, so the split alone no longer keeps them out.
- New rows are checked against ``--avoid`` sets (MARC-eval-unseen, the real-world rows) for 8-gram near-duplicates.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import re
from pathlib import Path
from typing import Any

from marc.dedup import find_duplicates
from marc.model_scoring import _to_decision, build_request, decision_signature, permuted_row
from marc.scenario_validator import validate_scenario

SEED = 20261206
SPARSE_SHARE = 0.10
ROUTINE_CONTEXT = {"region", "monthly_volume", "agent_payment_methods", "deadline"}
# context key -> words that show a gold reason or rationale relies on that fact
CONTEXT_WORDS = {
    "region": ("region", "residen", "located", "jurisdiction"),
    "monthly_volume": ("volume", "per month", "monthly", "/month", "contacts", "calls a month"),
    "agent_payment_methods": ("payment method", "card", "wallet", "crypto", "usdc", "x402", "paypal", "pay with"),
    "deadline": ("deadline", "by 20", "timeline", "launch date"),
}
# capability tags that name a channel or packaging, not a feature a person asks for
GENERIC_TAGS = {
    "saas_app", "workflow_integration", "local_cli", "http_api", "openapi_spec", "mcp_tool", "zapier", "rest_api", "api",
    "graphql", "graphql_api", "query_api", "cli_tool", "google", "facebook", "microsoft", "amazon", "archived",
    "business", "productivity", "developer tools", "developer_tools", "remote_http", "aggregators", "open_data",
    "other", "misc", "tools", "utilities", "service", "saas", "app", "cloud",
}


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _with(row: dict, request: dict | None = None, decision: dict | None = None, **extra: Any) -> dict:
    """A copy of a MARC row with its request and/or gold replaced, messages kept in step."""
    out = {**row, **extra}
    msgs = [dict(m) for m in row["messages"]]
    if request is not None:
        out["request_json"] = _dump(request)
        msgs[1]["content"] = out["request_json"]
    if decision is not None:
        out["expected_decision_json"] = _dump(decision)
        msgs[2]["content"] = out["expected_decision_json"]
    out["messages"] = msgs
    return out


def signature(row: dict) -> tuple:
    return decision_signature(_to_decision(json.loads(row["expected_decision_json"])))


def validate(row: dict) -> list[str]:
    req = build_request(json.loads(row["request_json"]), row["id"])
    dec = _to_decision(json.loads(row["expected_decision_json"]))
    return validate_scenario(req, dec, json.loads(row["label_meta_json"])).errors


def reshuffle(row: dict, rng: random.Random) -> dict:
    """Candidates in a new order; rejected_services follow it. The decision signature must not change."""
    p = permuted_row(row, rng)
    order = [c["service_id"] for c in json.loads(p["request_json"])["candidates"]]
    pos = {sid: i for i, sid in enumerate(order)}
    gold = json.loads(row["expected_decision_json"])
    gold["rejected_services"] = sorted(gold.get("rejected_services") or [], key=lambda r: pos.get(r.get("service_id"), 1e9))
    out = _with(p, decision=gold, id=row["id"] + "-p2")
    if signature(out) != signature(row):
        raise SystemExit(f"reshuffle changed the decision of {row['id']}")
    return out


def _constraint_key(c: dict) -> tuple:
    return (c.get("key"), c.get("op"), _dump(c.get("value")))


def sparse_candidate(row: dict) -> bool:
    req = json.loads(row["request_json"])
    meta = json.loads(row["label_meta_json"])
    nl_text = (req.get("natural_language_constraints") or "").strip()
    if not nl_text:
        return False
    nl = {_constraint_key(c) for c in meta.get("nl_hard_constraints") or []}
    hard = [c for c in req.get("structured_constraints") or [] if c.get("enforcement", "hard") == "hard"]
    if any(_constraint_key(c) not in nl for c in hard):
        return False
    if not all(_stated(c, nl_text) for c in hard):
        return False
    ctx = req.get("context") or {}
    if not set(ctx) <= ROUTINE_CONTEXT:
        return False
    gold = json.loads(row["expected_decision_json"])
    said = (req.get("intent", "") + " " + nl_text).lower()
    reasons = " ".join([gold.get("rationale", "")] + [str(r.get("reason", "")) for r in gold.get("rejected_services") or []])
    reasons += " " + _dump(gold.get("abstention") or {})
    reasons = reasons.lower()
    for key in ctx:
        for w in CONTEXT_WORDS[key]:
            if w in reasons and w not in said:
                return False
    return True


def _num_forms(v: float) -> set[str]:
    out = {repr(v), str(v)}
    if float(v).is_integer():
        i = int(v)
        out |= {str(i), f"{i:,}"}
        if i >= 1000 and i % 1000 == 0:
            out |= {f"{i // 1000}k", f"{i // 1000} k", f"{i // 1000}K"}
        if i >= 1_000_000 and i % 1_000_000 == 0:
            out |= {f"{i // 1_000_000}m", f"{i // 1_000_000} m", f"{i // 1_000_000} million", f"{i // 1_000_000}M"}
    return out


def _stated(c: dict, text: str) -> bool:
    """The NL text states this hard constraint: its value (numbers, strings, list items) or, for a boolean or
    existence check, a word of its field name."""
    t = text.lower()
    v = c.get("value")
    words = [w for w in re.split(r"[._]", str(c.get("key", "")).lower()) if len(w) > 3]

    def has_word(w: str) -> bool:
        return re.search(r"\b" + re.escape(w.lower()[:5]), t) is not None

    if isinstance(v, bool) or v is None or c.get("op") == "exists":
        return any(has_word(w) for w in words)
    if isinstance(v, (int, float)):
        return any(f in text for f in _num_forms(v))
    items = v if isinstance(v, list) else [v]
    return all(re.search(r"\b" + re.escape(str(x).lower()) + r"\b", t) for x in items)


def make_sparse(row: dict) -> dict | None:
    req = json.loads(row["request_json"])
    req["context"] = {}
    req["structured_constraints"] = []
    # max_total_budget_usd stays: gold rationales cite it, and it is a separate field from the constraints
    out = _with(row, request=req, id=row["id"].replace("-p2", "") + "-sparse")
    return out if not validate(out) else None


# ---------------- near-miss pairs ----------------

# feature phrase as matched in a listing's description -> how a person asks for it
FEATURES = {
    "self-hosted": "self-hosting", "open-source": "an open-source codebase", "open source": "an open-source codebase",
    "webhook": "webhooks", "real-time": "real-time updates", "pdf": "PDF handling", "markdown": "Markdown support",
    "rest api": "a REST API", "graphql": "a GraphQL API", "sdk": "an SDK",
    "voice": "voice support", "sms": "SMS", "whatsapp": "WhatsApp messaging", "csv": "CSV import or export", "audit log": "audit logs", "scheduling": "scheduling", "booking": "online booking", "appointment": "appointment booking",
    "reminder": "reminders", "mobile app": "a mobile app", "android": "an Android app",
    "email marketing": "email marketing", "subscription": "subscription billing", "translation": "translation",
    "summariz": "summarization", "image generation": "image generation", "time tracking": "time tracking",
    "transcription": "transcription", "speech-to-text": "speech-to-text", "offline": "offline use", "sso": "SSO",
    "single sign-on": "single sign-on", "free tier": "a free tier", "free plan": "a free plan",
    "on-premise": "on-premise deployment", "kubernetes": "Kubernetes support", "docker": "Docker deployment",
    "serverless": "serverless deployment", "gpu": "GPU compute", "postgres": "Postgres support",
    "usdc": "USDC payments", "solana": "Solana support", "ethereum": "Ethereum support", "wallet": "wallet support",
    "stablecoin": "stablecoin payments", "crawl": "crawling",
    "scrap": "web scraping", "weather": "weather data", "maps": "maps", "chatbot": "a chatbot", "inventory": "inventory tracking", "ticketing": "ticketing", "ocr": "OCR",
    "push notification": "push notifications", "landing page": "landing pages", "survey": "surveys",
    "quiz": "quizzes", "sentiment": "sentiment analysis", "google sheets": "Google Sheets sync",
    "knowledge base": "a knowledge base", "payroll": "payroll", "shipping": "shipping labels",
    "hipaa": "HIPAA compliance", "gdpr": "GDPR compliance", "e-signature": "e-signatures", "live chat": "live chat",
    "kanban": "kanban boards", "s3": "S3-compatible storage",
}
CATEGORY_SKIP = {"zapier", "google", "facebook", "microsoft", "amazon", "archived", "other", "open_data"}


def _has(c: dict, phrase: str) -> bool:
    return re.search(r"\b" + re.escape(phrase), (c.get("description") or "").lower()) is not None


# words that, in a listing, suggest it may offer the feature after all: such a listing is never used as one that lacks it
NEAR_WORDS = {
    "voice": ("voice", "call", "phone", "voip", "dial"), "free tier": ("free",), "free plan": ("free",),
    "android": ("android", "mobile", "devices", "iphone", "ios", "app store"), "real-time": ("real", "live", "stream"),
    "gpu": ("gpu", "h100", "nvidia", "cuda", "a100", "4090"), "chatbot": ("chat", "bot", "conversation"),
    "kanban": ("kanban", "board"), "crawl": ("crawl", "scrap", "spider"), "scrap": ("crawl", "scrap", "extract"),
    "postgres": ("postgres", "sql", "database"), "sms": ("sms", "text messag", "phone"), "webhook": ("webhook", "event"),
    "self-hosted": ("self", "host", "open-source", "open source", "on-prem"), "open-source": ("open", "source", "github"),
    "open source": ("open", "source", "github"), "mobile app": ("mobile", "ios", "android", "iphone", "app store"),
    "sso": ("sso", "single sign", "saml", "okta"), "single sign-on": ("sso", "single sign", "saml", "okta"),
    "transcription": ("transcri", "speech", "audio"), "speech-to-text": ("transcri", "speech", "audio"),
    "summariz": ("summar",), "translation": ("translat", "language"), "whatsapp": ("whatsapp", "messag"),
    "time tracking": ("time", "track", "timesheet"), "booking": ("book", "schedul", "appointment", "reserv"),
    "appointment": ("book", "schedul", "appointment"), "scheduling": ("schedul", "book", "calendar"),
    "usdc": ("usdc", "stablecoin", "crypto", "x402"), "stablecoin": ("usdc", "stablecoin", "crypto"),
    "wallet": ("wallet", "crypto"), "ethereum": ("ethereum", "evm", "eth", "multi-chain", "multi-blockchain", "cross-chain", "chains"), "solana": ("solana",),
    "graphql": ("graphql", "query"), "subscription": ("subscription", "recurring", "billing"),
    "email marketing": ("email", "newsletter", "campaign"), "image generation": ("image", "generat", "art"),
    "ocr": ("ocr", "text recogn", "scan", "extract"), "sentiment": ("sentiment", "emotion", "opinion"),
}


def _lacks(c: dict, phrase: str) -> bool:
    text = " ".join([c.get("description") or "", c.get("name") or "", " ".join(c.get("capabilities") or [])]).lower()
    text = text.replace("_", " ")
    words = NEAR_WORDS.get(phrase) or tuple(w for w in re.split(r"[\s-]+", phrase) if len(w) >= 3 and w not in ("api", "app"))
    return not any(w in text for w in words) and phrase.replace("-", "") not in text.replace("-", "")


def _tokens(c: dict) -> set[str]:
    text = " ".join([c.get("description") or "", " ".join(c.get("capabilities") or [])]).lower()
    return set(re.findall(r"[a-z]{4,}", text))


INTENTS = [
    "Which {cat} service should I use? It has to support {f}.",
    "I'm looking for a {cat} tool with {f}. What would you recommend?",
    "Is there a {cat} service that offers {f}? That part is essential for me.",
    "The author is asking for a {cat} service that offers {f}.",
    "Need a recommendation: a {cat} option that comes with {f}.",
    "What {cat} service gives me {f}? I need it for a side project.",
    "Looking for an alternative in {cat} that provides {f}.",
    "The poster wants a {cat} product that includes {f} out of the box.",
]
NL = [
    "It must support {f}.",
    "{F} is a hard requirement.",
    "Must offer {f}; anything without it is no use.",
    "Has to provide {f}.",
    "{F} is required.",
]


def build_pool(marc_rows: list[dict]) -> dict[str, dict]:
    """Real catalog services seen in train rows (each row's ``seed_service_ids``), one per name."""
    pool: dict[str, dict] = {}
    for r in marc_rows:
        seeds = set(json.loads(r["label_meta_json"]).get("seed_service_ids") or [])
        for c in json.loads(r["request_json"])["candidates"]:
            if c["service_id"] in seeds:
                pool.setdefault(c["name"], c)
    return pool


def near_miss_pairs(pool: dict[str, dict], n_pairs: int, rng: random.Random, system_prompt: str) -> list[dict]:
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for c in pool.values():
        for k in c.get("categories") or []:
            if k.lower() not in CATEGORY_SKIP and "_" not in k and k[:1].isupper():
                by_cat[k].append(c)
    options = []  # (category, phrase, holder, lackers)
    for phrase in FEATURES:
        for h in pool.values():
            if not _has(h, phrase):
                continue
            for cat in h.get("categories") or []:
                lack = [c for c in by_cat.get(cat, []) if c["name"] != h["name"] and _lacks(c, phrase)]
                if len(lack) >= 3:
                    options.append((cat, phrase, h, lack))
    options.sort(key=lambda o: (o[0], o[1], o[2]["name"]))
    rng.shuffle(options)
    out: list[dict] = []
    used_cat, used_feat, used_holder = collections.Counter(), collections.Counter(), set()
    for cat, phrase, holder, lackers in options:
        if len(out) >= 2 * n_pairs:
            break
        if used_cat[cat] >= 8 or used_feat[phrase] >= 10 or holder["name"] in used_holder:
            continue
        k = min(len(lackers), rng.randint(3, 6))
        ht = _tokens(holder)
        ranked = sorted(lackers, key=lambda c: (-len(_tokens(c) & ht), c["name"]))
        closest = ranked[0]
        rest = [c for c in lackers if c is not closest]
        others = [closest] + rng.sample(rest, k - 1)
        pair = _pair(cat, phrase, holder, others, closest, rng, system_prompt, len(out) // 2)
        if pair:
            out += pair
            used_cat[cat] += 1
            used_feat[phrase] += 1
            used_holder.add(holder["name"])
    return out


def _gold(dt: str, cands: list[dict], f: str, pick: dict | None, closest: dict) -> dict:
    rejected = []
    for c in cands:
        if pick is not None and c["service_id"] == pick["service_id"]:
            continue
        if c["service_id"] == closest["service_id"]:
            reason = f"Closest match in the same area, but its listing does not mention {f}, which the request requires."
        else:
            reason = f"Its listing does not mention {f}, which the request requires."
        rejected.append({"service_id": c["service_id"], "reason": reason})
    if dt == "abstain":
        return {"decision_type": "abstain", "selected_services": [], "rejected_services": rejected, "workflow_steps": [],
                "confidence": 0.78,
                "abstention": {"abstained": True, "reason_code": "missing_required_capability",
                               "unmet_constraints": [f"must support {f}"], "clarification_needed": None},
                "evidence_refs": [], "preference_tradeoffs": [],
                "rationale": f"No candidate states {f}. {closest['name']} is the closest, but nothing in its listing "
                             f"says it offers {f}, and an unstated feature cannot be assumed, so nothing fits."}
    return {"decision_type": "single", "selected_services": [pick["service_id"]], "rejected_services": rejected,
            "workflow_steps": [], "confidence": 0.86,
            "abstention": {"abstained": False, "reason_code": "", "unmet_constraints": [], "clarification_needed": None},
            "evidence_refs": [], "preference_tradeoffs": [],
            "rationale": f"{pick['name']} is the only candidate whose listing states {f}, which the request requires; "
                         f"the others cover the same area without it."}


def _pair(cat, phrase, holder, others, closest, rng, system_prompt, idx) -> list[dict] | None:
    f = FEATURES[phrase]
    intent = rng.choice(INTENTS).format(cat=cat.lower(), f=f)
    intent = re.sub(r"\ba ([aeiou])", r"an \1", intent)
    nl = rng.choice(NL).format(f=f, F=f[:1].upper() + f[1:])
    meta = {"nl_hard_constraints": [{"key": "description", "op": "contains", "value": phrase, "enforcement": "hard"}],
            "judgment_exclusions": [], "required_capabilities": [], "clarification": None,
            "why_not_naive": f"The closest candidate, {closest['name']}, does not state {f}.",
            "seed_service_ids": [c["service_id"] for c in others] + [holder["service_id"]]}
    rows = []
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
        req = {"intent": intent, "candidates": cands, "natural_language_constraints": nl, "structured_constraints": [],
               "max_total_budget_usd": None, "context": {}}
        gold = _gold(dt, cands, f, pick, closest)
        row = {"id": f"marc-r5nm-{idx:04d}-{dt}", "kind": "marc", "scenario_type": "near_miss_" + dt,
               "decision_type": dt, "topology": None,
               "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": _dump(req)},
                            {"role": "assistant", "content": _dump(gold)}],
               "request_json": _dump(req), "expected_decision_json": _dump(gold), "label_meta_json": _dump(meta),
               "provenance_json": _dump({"builder": "marc/r5_data.py near_miss", "category": cat, "feature": phrase,
                                         "closest": closest["service_id"], "holder": holder["service_id"]}),
               "license": "apache-2.0", "source": "MARC (Singularity Layer): templated near-miss pair, code-validated"}
        if validate(row):
            return None
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--avoid", type=Path, action="append", default=[])
    ap.add_argument("--pairs", type=int, default=250)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(SEED)
    held = {r["id"] for r in _read(a.heldout)}
    default = [r for r in _read(a.train_dir / "data" / "train.jsonl") if r["id"] not in held]
    typed = _read(a.train_dir / "subsets" / "typed_decisions" / "train.jsonl")
    extra = _read(a.train_dir / "subsets" / "warmup_tool_decision_extra" / "train.jsonl")
    pass_a = default + typed + extra
    marc = [r for r in default if r["kind"] == "marc"]
    system_prompt = marc[0]["messages"][0]["content"]

    pass_b = [reshuffle(r, rng) if r["kind"] == "marc" else {**r, "id": r["id"] + "-p2"} for r in pass_a]
    # sparse rewrites: 10% per mode, pro rata
    stats = collections.Counter()
    by_mode = collections.defaultdict(list)
    for i, r in enumerate(pass_b):
        if r["kind"] == "marc":
            by_mode[r["decision_type"]].append(i)
    sparse_idx: set[int] = set()
    valid: dict[str, list[tuple[int, dict]]] = {}
    for mode, idxs in by_mode.items():
        elig = [i for i in idxs if sparse_candidate(pass_b[i])]
        stats[f"sparse_eligible_{mode}"] = len(elig)
        valid[mode] = []
        for i in elig:
            s = make_sparse(pass_b[i])
            if s is None:
                stats[f"sparse_failed_validation_{mode}"] += 1
            else:
                valid[mode].append((i, s))
    # one share for every mode, so sparse-looking rows carry round 3's mode mix (no "sparse means abstain" prior)
    share = min([SPARSE_SHARE] + [len(valid[m]) / len(by_mode[m]) for m in by_mode])
    stats["sparse_share"] = round(share, 4)
    for mode in by_mode:
        target = round(share * len(by_mode[mode]))
        picks = rng.sample(valid[mode], target)
        for i, s in picks:
            pass_b[i] = s
            sparse_idx.add(i)
        stats[f"sparse_{mode}"] = target

    # near-miss pairs replace pass-B MARC rows of the same mode (not sparse ones)
    pool = build_pool(marc)
    pairs = near_miss_pairs(pool, a.pairs, rng, system_prompt)
    def as_req(r: dict) -> dict:
        rq = r.get("request") or json.loads(r["request_json"])
        return {"id": r["id"], "request": rq}

    avoid = [as_req(r) for p in a.avoid for r in _read(p)]
    dups = find_duplicates([as_req(p) for p in pairs], avoid, threshold=0.6) if avoid else {"exact": [], "near": []}
    dup_ids = {d[0] for d in dups["exact"] + dups["near"]}
    if dup_ids:
        bad_pairs = {i.rsplit("-", 1)[0] for i in dup_ids}
        pairs = [p for p in pairs if p["id"].rsplit("-", 1)[0] not in bad_pairs]
    nm = collections.Counter(p["decision_type"] for p in pairs)
    for mode, n in nm.items():
        cand = [i for i in by_mode[mode] if i not in sparse_idx]
        drop = set(rng.sample(cand, n))
        for i in drop:
            pass_b[i] = None
    pass_b = [r for r in pass_b if r is not None] + pairs

    out = pass_a + pass_b
    rng.shuffle(out)
    d = a.out / "subsets" / "r5_mix"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "train.jsonl").open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(_dump(r) + "\n")
    for name, rows in (("sparse", [r for r in pass_b if r["id"].endswith("-sparse")]), ("near_miss", pairs)):
        with (a.out / f"{name}_rows.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(_dump(r) + "\n")

    def mix(rows):
        return dict(collections.Counter(r["kind"] if r["kind"] != "marc" else "marc_" + r["decision_type"] for r in rows))

    report = {
        "rows": len(out), "pass_a": len(pass_a), "pass_b": len(pass_b), "heldout_excluded": len(held),
        "heldout_ids_present": sum(1 for r in out if r["id"].split("-p2")[0].replace("-sparse", "") in held),
        "pass_a_mix": mix(pass_a), "pass_b_mix": mix(pass_b), "near_miss": dict(nm),
        "near_miss_dups_dropped": len(dup_ids), "near_miss_categories": len({json.loads(p["provenance_json"])["category"] for p in pairs}),
        "chars_pass_a": sum(len(_dump(r["messages"])) for r in pass_a),
        "chars_pass_b": sum(len(_dump(r["messages"])) for r in pass_b),
        **stats,
    }
    (a.out / "r5_data_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
