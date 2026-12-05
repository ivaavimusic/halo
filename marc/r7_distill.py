"""Round 7: distil "which service" decisions on real-style asks from two open-licence teachers.

    python3 -m marc.r7_distill collect  --out-dir <dir> --exclude <posts/rows jsonl> ...   # HN Algolia + Stack Exchange
    python3 -m marc.r7_distill extract  --out-dir <dir>                                    # cheap model, as marc.realworld
    python3 -m marc.r7_distill build    --out-dir <dir> --catalog <enriched_catalog.jsonl> --eval <MARC-eval test.jsonl>
    python3 -m marc.r7_distill label    --out-dir <dir> --teacher a|b
    python3 -m marc.r7_distill finalize --out-dir <dir> --avoid <rows jsonl> ...

Same pipeline as ``marc.realworld`` (collect -> extract the poster's need and limits -> retrieve real catalog
candidates -> label), with four changes:
  * volume: many more HN / Stack Exchange queries and result pages; every URL of an earlier collection excluded;
  * eval isolation: candidates come only from catalog entries whose name and provider never appear in
    MARC-eval-unseen (that eval has 0 providers shared with train, and this keeps it so);
  * a balanced mix: the pick step also marks which candidates can do the core job ("fits"). An ask with fits is
    built as either "none fits" (every fit removed, the same-kind alternatives kept) or "one fits" (exactly one fit
    kept), alternating by a hash of the URL; asks without fits are kept as built. The teachers decide the label;
    the variant is only a prior;
  * the labels come from two teachers of different families (DeepSeek V4.1 Flash, GLM-5.3-Flash; both MIT), with
    the real-world prompt and schema hint. A row is kept only when both parse and agree on mode, services and edges.
Kept rows are in the MARC training format: the realworld system prompt (identical to MARC-train's), the request,
and the agreed decision (DeepSeek's text, normalised to MARC's output keys) as the assistant turn.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marc.llm_clients import SpendLedger, chat, parse_json_object, set_concurrency
from marc.model_scoring import _to_decision, decision_signature, parse_decision, with_schema_hint
from marc.realworld import EXTRACT, SYSTEM, Catalog, _get, _strip, opaque_id
from marc.scenario_gen import compact_candidate

CHEAP = ("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507")
TEACHERS = {"a": ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"), "b": ("nebius", "zai-org/GLM-5.3-Flash")}
# Spend caps per stage, USD; overridable from the environment (R7_CAP_<STAGE>).
WORKERS = int(os.environ.get("R7_WORKERS", "24"))  # Nebius served 24 parallel calls; 6 took ~1 call/s
CAPS = {"extract": 2.0, "build": 1.5, "label_a": 7.5, "label_b": 5.0}


def _cap(stage: str) -> dict[str, float]:
    return {"nebius": float(os.environ.get(f"R7_CAP_{stage.upper()}", CAPS[stage]))}


AREAS = [
    "transactional email", "email API", "SMS API", "SMS gateway", "voice API", "phone number API", "WhatsApp API",
    "push notifications", "payment processor", "payment gateway", "subscription billing", "invoicing", "payouts API",
    "crypto payments", "stablecoin API", "KYC API", "identity verification", "fraud detection API",
    "web scraping", "scraping API", "proxy service", "search API", "web search API", "SERP API", "geocoding",
    "maps API", "routing API", "address validation", "IP geolocation", "weather API", "air quality API",
    "CRM", "helpdesk", "live chat widget", "chatbot platform", "authentication", "auth provider", "SSO provider",
    "user management", "error monitoring", "error tracking", "uptime monitoring", "status page", "log management",
    "APM", "metrics hosting", "tracing", "vector database", "hosted Postgres", "database hosting", "managed Redis",
    "hosted MongoDB", "graph database hosting", "time series database", "LLM API", "inference API", "GPU cloud",
    "fine-tuning service", "embedding API", "speech to text", "transcription API", "text to speech", "voice cloning",
    "OCR", "document parsing", "invoice parsing", "PDF generation", "HTML to PDF", "e-signature", "translation API",
    "headless browser", "browser automation", "screenshot API", "object storage", "file upload service", "CDN",
    "image hosting", "image resizing API", "video hosting", "video transcoding", "live streaming API",
    "calendar API", "scheduling API", "booking system", "form builder", "survey tool", "newsletter",
    "mailing list", "email marketing", "analytics", "product analytics", "privacy analytics", "feature flags",
    "A/B testing", "background jobs", "job queue", "cron service", "message queue hosted", "webhook service",
    "workflow automation", "Zapier alternative", "ETL service", "data pipeline", "data warehouse",
    "stock market data", "financial data API", "forex API", "crypto price API", "blockchain node API",
    "accounting API", "bookkeeping", "payroll API", "tax calculation API", "shipping API", "package tracking",
    "inventory management", "ecommerce platform", "headless CMS", "static site hosting", "web hosting",
    "VPS hosting", "serverless hosting", "domain registrar", "DNS provider", "URL shortener", "QR code API",
    "image generation API", "text to image", "background removal API", "face recognition API", "moderation API",
    "sentiment analysis API", "news API", "RSS API", "social media API", "Twitter API alternative", "Reddit API",
    "MCP server", "AI agent tools", "agent memory", "RAG service", "LLM observability", "prompt management",
    "secrets manager", "password manager team", "VPN service", "backup service", "CI service", "code hosting",
    "team chat", "video conferencing API", "screen recording", "wiki", "project management", "time tracking",
    "HR software", "applicant tracking", "e-commerce search", "recommendation API", "map tiles",
    "open data API", "government data API", "sports data API", "flight data API", "travel API", "hotel API",
    "real estate API", "company data API", "email verification", "phone validation", "lead enrichment",
]
HN_EXTRA = ["recommend a service", "which provider", "alternative to", "looking for an API", "best API for",
            "what do you use for", "cheapest way to", "self hosted alternative", "SaaS recommendation"]
SE_TERMS = ["API", "web service", "online service", "hosted", "SaaS", "cloud", "email", "SMS", "payment", "OCR",
            "translation", "geocoding", "maps", "storage", "backup", "monitoring", "analytics", "notification",
            "speech", "transcription", "PDF", "invoice", "CRM", "chat", "video", "image", "database", "search",
            "scraping", "calendar", "forms", "survey", "hosting", "DNS", "authentication", "weather", "stock",
            "shipping", "booking", "free tier"]


def collect(out: Path, exclude: list[Path], max_posts: int) -> None:
    posts: dict[str, dict] = {}
    seen: set[str] = set()
    for f in exclude:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            seen.add(r.get("url") or json.loads(r.get("provenance_json") or "{}").get("url"))
    out.mkdir(parents=True, exist_ok=True)
    for q in AREAS + HN_EXTRA:
        for page in (0, 1):
            try:
                d = _get("https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
                    {"query": q, "tags": "ask_hn", "hitsPerPage": 50, "page": page}))
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                print("hn", q, page, exc)
                continue
            for h in d["hits"]:
                url = f"https://news.ycombinator.com/item?id={h['objectID']}"
                if url in seen or url in posts:
                    continue
                text = _strip(h.get("story_text") or "")
                posts[url] = {"source": "hacker_news", "url": url, "date": h["created_at"][:10], "title": h["title"],
                              "text": text[:3000], "query": q}
            if d.get("nbPages", 0) <= page + 1:
                break
    n_hn = len(posts)
    se_calls = 0
    for q in SE_TERMS:
        for page in (1, 2, 3):
            try:
                d = _get("https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode(
                    {"site": "softwarerecs", "q": q, "pagesize": 100, "filter": "withbody", "sort": "relevance",
                     "page": page}))
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                print("se", q, page, exc)
                break
            se_calls += 1
            for i in d.get("items", []):
                if i["link"] in seen or i["link"] in posts:
                    continue
                posts[i["link"]] = {"source": "softwarerecs_stackexchange", "url": i["link"],
                                    "date": time.strftime("%Y-%m-%d", time.gmtime(i["creation_date"])),
                                    "title": _strip(i["title"]), "text": _strip(i["body"])[:3000], "query": q}
            time.sleep(max(0.5, float(d.get("backoff", 0))))
            if not d.get("has_more"):
                break
    # HN asks without a body are titles only; keep them (real asks are often one line) but drop empty titles
    rows = [p for p in posts.values() if p["title"]]
    random.Random(7).shuffle(rows)
    rows = rows[:max_posts]
    (out / "posts.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in rows))
    print(json.dumps({"hn": n_hn, "se": len(posts) - n_hn, "se_calls": se_calls, "excluded_urls": len(seen),
                      "kept": len(rows), "sources": collections.Counter(p["source"] for p in rows)}))


def extract(out: Path) -> None:
    posts = [json.loads(line) for line in (out / "posts.jsonl").read_text().splitlines()]
    ledger = SpendLedger(out / "spend_extract.jsonl", _cap("extract"), since="2000-01-01")
    done = {}
    if (out / "extracted.jsonl").exists():
        for line in (out / "extracted.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "error" not in r["extract"]:
                done[r["url"]] = r

    def one(p: dict) -> dict:
        msg = [{"role": "system", "content": EXTRACT},
               {"role": "user", "content": json.dumps({"title": p["title"], "url": p["url"], "text": p["text"]})}]
        try:
            text, _ = chat(*CHEAP, msg, ledger, max_tokens=500, temperature=0.0, tag="r7-extract", timeout=90)
            return {**p, "extract": parse_json_object(text)}
        except Exception as exc:  # noqa: BLE001
            return {**p, "extract": {"error": str(exc)[:200]}}

    todo = [p for p in posts if p["url"] not in done]
    with ThreadPoolExecutor(WORKERS) as pool:
        res = list(pool.map(one, todo))
    allres = list(done.values()) + res
    (out / "extracted.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allres))
    keep = [r for r in allres if r["extract"].get("is_service_question") and r["extract"].get("intent")]
    for r in keep:
        r["date"] = r.get("date") or r["extract"].get("post_date") or None
    (out / "asks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    errs = sum(1 for r in allres if "error" in r["extract"])
    print(f"{len(keep)} of {len(allres)} posts are service questions ({errs} errors); spend {ledger.summary()}")


PICK = """A software agent must choose a service for the request below. From the numbered catalog entries:
1. "picks": the ones that are genuine options an engineer would actually consider for this job (same kind of
   service), 2 to 10 of them. Include options that fail the poster's limits if they are the obvious alternatives.
   Never include entries unrelated to the job. If fewer than 2 entries fit, return an empty list.
2. "fits": the subset of picks whose own description clearly shows they can do the core job the request needs
   (ignore price and the poster's other limits here). Empty if none clearly can.
Return JSON: {"picks": [<entry numbers>], "fits": [<entry numbers>]}"""


def _eval_isolated(catalog_path: Path, eval_path: Path, tmp: Path) -> Path:
    names, providers = set(), set()
    for line in eval_path.read_text().splitlines():
        for c in json.loads(json.loads(line)["request_json"])["candidates"]:
            names.add(c["name"].strip().lower())
            providers.add(str(c.get("provider") or "").strip().lower())
    keep = []
    for line in catalog_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["name"].strip().lower() in names or str(r.get("provider") or "").strip().lower() in providers:
            continue
        keep.append(line)
    tmp.write_text("\n".join(keep) + "\n")
    return tmp


def _variant(url: str) -> str:
    return "none_fits" if int(hashlib.sha256(url.encode()).hexdigest(), 16) % 2 else "one_fits"


def build(out: Path, catalog_path: Path, eval_path: Path) -> None:
    asks = [json.loads(line) for line in (out / "asks.jsonl").read_text().splitlines()]
    iso = _eval_isolated(catalog_path, eval_path, out / "catalog_eval_isolated.jsonl")
    cat = Catalog(iso)
    ledger = SpendLedger(out / "spend_build.jsonl", _cap("build"), since="2000-01-01")

    def one(a: dict) -> dict | None:
        e = a["extract"]
        idx: list[int] = []
        terms = [str(t) for t in (e.get("search_terms") or []) if t]
        for q in [" ".join(terms), e["intent"], *terms]:
            for i in cat.search(q, 8):
                if i not in idx:
                    idx.append(i)
        idx = idx[:30]
        if len(idx) < 2:
            return None
        listing = [{"n": j, "name": cat.rows[i]["name"], "protocol": cat.rows[i]["protocol"],
                    "description": (cat.rows[i].get("description") or "")[:160]} for j, i in enumerate(idx)]
        msg = [{"role": "system", "content": PICK},
               {"role": "user", "content": json.dumps({"request": e["intent"], "limits": e.get("natural_language_constraints"),
                                                       "catalog": listing}, ensure_ascii=False)}]
        try:
            text, _ = chat(*CHEAP, msg, ledger, max_tokens=250, temperature=0.0, tag="r7-pick", timeout=90)
            obj = parse_json_object(text)
            picks = [int(p) for p in obj.get("picks", []) if 0 <= int(p) < len(idx)]
            fits = [int(p) for p in obj.get("fits", []) if 0 <= int(p) < len(idx)]
        except Exception:  # noqa: BLE001
            return None
        picks = list(dict.fromkeys(picks))[:10]
        fits = [p for p in dict.fromkeys(fits) if p in picks]
        rng = random.Random(a["url"])
        variant = "natural" if not fits else _variant(a["url"])
        if variant == "none_fits":
            chosen = [p for p in picks if p not in fits]
        elif variant == "one_fits":
            keep_fit = rng.choice(fits)
            chosen = [p for p in picks if p not in fits or p == keep_fit]
        else:
            chosen = picks
        if len(chosen) < 2:
            if variant == "none_fits" and len(picks) >= 2:  # too few alternatives to remove every fit: keep as built
                chosen, variant = picks, "natural_fallback"
            else:
                return None
        cands = []
        for p in chosen:
            c = compact_candidate(cat.rows[idx[p]])
            cands.append({**c, "service_id": opaque_id(c["service_id"])})
        rng.shuffle(cands)
        request = {"intent": e["intent"], "natural_language_constraints": e.get("natural_language_constraints") or "",
                   "structured_constraints": [], "max_total_budget_usd": None, "context": {}, "candidates": cands}
        rid = "marc-r7rw-" + hashlib.sha256(a["url"].encode()).hexdigest()[:10]
        return {
            "id": rid, "kind": "marc", "scenario_type": f"realstyle_{variant}", "decision_type": None, "topology": None,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(request, ensure_ascii=False)}],
            "request_json": json.dumps(request, ensure_ascii=False), "expected_decision_json": None,
            "label_meta_json": json.dumps({"nl_hard_constraints": [], "judgment_exclusions": [],
                                           "required_capabilities": [], "missing_fact": e.get("missing_fact") or ""}),
            "provenance_json": json.dumps({"builder": "marc/r7_distill.py", "source": a["source"], "url": a["url"],
                                           "post_date": a.get("date"), "title": a["title"], "variant": variant,
                                           "fit_names": [cat.rows[idx[p]]["name"] for p in fits],
                                           "catalog_ids": [cat.rows[idx[p]]["service_id"] for p in chosen]},
                                          ensure_ascii=False),
        }

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [r for r in pool.map(one, asks) if r]
    (out / "unlabeled.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"requests": len(rows), "of_asks": len(asks),
                      "variants": collections.Counter(json.loads(r["provenance_json"])["variant"] for r in rows),
                      "spend": ledger.summary()}))


def label(out: Path, teacher: str, limit: int) -> None:
    prov, model = TEACHERS[teacher]
    rows = [json.loads(line) for line in (out / "unlabeled.jsonl").read_text().splitlines()]
    if teacher == "b":  # only rows the first teacher answered: a row without its label can never be kept
        a = {json.loads(x)["id"] for x in (out / "labels_a.jsonl").read_text().splitlines()
             if parse_decision(json.loads(x)["text"])}
        rows = [r for r in rows if r["id"] in a]
    path = out / f"labels_{teacher}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if parse_decision(r["text"]) is not None or r.get("final"):
                done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]
    if limit:
        todo = todo[:limit]
    ledger = SpendLedger(out / f"spend_label_{teacher}.jsonl", _cap(f"label_{teacher}"), since="2000-01-01")
    max_tokens = 6000 if teacher == "a" else 8000  # at 4,096: GLM-5.3-Flash ran out of reasoning on 10/53 real asks, DeepSeek on 3/24

    def one(row: dict) -> dict:
        try:
            text, usage = chat(prov, model, with_schema_hint(row["messages"]), ledger, max_tokens=max_tokens,
                               temperature=0.0, json_mode=False, tag=f"r7-label-{teacher}", timeout=300)
        except Exception as exc:  # noqa: BLE001
            text, usage = f"ERROR {exc}"[:300], {}
        return {"id": row["id"], "model": model, "text": text,
                "completion_tokens": usage.get("completion_tokens"), "final": bool(usage)}

    res: list[dict] = []
    for start in range(0, len(todo), 300):  # save every 300 rows, so a stop or a cap loses little
        with ThreadPoolExecutor(WORKERS) as pool:
            res += list(pool.map(one, todo[start:start + 300]))
        allres = list(done.values()) + res
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allres))
        print(f"teacher {teacher}: {len(res)}/{len(todo)} done; spend {ledger.summary()}", flush=True)
        if any("SpendCapReached" in r["text"] or "cap $" in r["text"] for r in res[-300:]):
            break
    allres = list(done.values()) + res
    parsed = sum(1 for r in allres if parse_decision(r["text"]))
    print(f"teacher {teacher}: {len(res)} calls, {parsed}/{len(allres)} parsed; spend {ledger.summary()}")


NEAR_DUP = 0.6  # as marc.r3_data (not imported: it pulls pandas in through aux_data)


def _toks(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _grams(s: str, n: int = 8) -> set[bytes]:
    t = _toks(s)
    return {hashlib.md5(" ".join(t[i:i + n]).encode()).digest()[:8] for i in range(max(0, len(t) - n + 1))}


class TestIndex:
    """Exact (normalised) or 8-gram near-duplicate (>= NEAR_DUP of the shorter text) match, as marc.r3_data."""

    def __init__(self, items: dict[str, str]):
        self.grams = {k: _grams(v) for k, v in items.items()}
        self.exact = {" ".join(_toks(v)) for v in items.values()}
        self.idx: dict[bytes, set[str]] = collections.defaultdict(set)
        for k, g in self.grams.items():
            for x in g:
                self.idx[x].add(k)

    def match(self, text: str) -> str | None:
        if " ".join(_toks(text)) in self.exact:
            return "exact"
        g = _grams(text)
        hits = collections.Counter(k for x in g for k in self.idx.get(x, ()))
        for k, h in hits.items():
            if h / max(1, min(len(g), len(self.grams[k]))) >= NEAR_DUP:
                return "near:" + k.split(":")[0]
        return None


KEYS = ("decision_type", "selected_services", "rejected_services", "workflow_steps", "confidence", "abstention",
        "evidence_refs", "preference_tradeoffs", "rationale")


def _normalise(d: dict, cand_ids: set[str]) -> dict:
    mode = d["decision_type"]
    abst = d.get("abstention") if isinstance(d.get("abstention"), dict) else {}
    out = {
        "decision_type": mode,
        "selected_services": [str(s) for s in d.get("selected_services") or []] if mode in ("single", "workflow") else [],
        "rejected_services": [{"service_id": str(r.get("service_id")), "reason": str(r.get("reason") or "")}
                              for r in d.get("rejected_services") or []
                              if isinstance(r, dict) and str(r.get("service_id")) in cand_ids],
        "workflow_steps": [{"step_id": str(s["step_id"]), "service_id": str(s["service_id"]),
                            "depends_on": [str(x) for x in s.get("depends_on") or []]}
                           for s in d.get("workflow_steps") or [] if isinstance(s, dict) and "step_id" in s
                           and "service_id" in s] if mode == "workflow" else [],
        "confidence": round(min(1.0, max(0.0, float(d.get("confidence") or 0.0))), 2),
        "abstention": {"abstained": mode in ("abstain", "clarify"),
                       "reason_code": str(abst.get("reason_code") or "") if mode in ("abstain", "clarify") else "",
                       "unmet_constraints": [str(x) for x in abst.get("unmet_constraints") or []] if mode in ("abstain", "clarify") else [],
                       "clarification_needed": (abst.get("clarification_needed") or None) if mode == "clarify" else None},
        "evidence_refs": [], "preference_tradeoffs": [],
        "rationale": str(d.get("rationale") or ""),
    }
    return out


def finalize(out: Path, avoid: list[Path], max_abstain_ratio: float) -> None:
    rows = {json.loads(x)["id"]: json.loads(x) for x in (out / "unlabeled.jsonl").read_text().splitlines()}
    labs = {}
    for t in ("a", "b"):
        labs[t] = {json.loads(x)["id"]: json.loads(x)["text"] for x in (out / f"labels_{t}.jsonl").read_text().splitlines()}
    seen = {}
    for f in avoid:  # real-world 53, holdout 49, MARC-eval-unseen, held-out dev: their intents are "seen"
        for line in f.read_text().splitlines():
            t = json.loads(line)
            try:
                seen[f"{f.name}:{t['id']}"] = json.loads(t["request_json"])["intent"]
            except (KeyError, ValueError):
                u = next(m["content"] for m in t["messages"] if m["role"] == "user")
                seen[f"{f.name}:{t['id']}"] = (json.loads(u).get("intent") if u.startswith("{") else u) or u
    index = TestIndex(seen)
    kept, disagree, dup_eval, dup_self, invalid = [], [], 0, 0, 0
    own: dict[str, str] = {}
    stats = collections.Counter()
    for rid, row in rows.items():
        if rid not in labs["a"] or rid not in labs["b"]:
            stats["unlabelled_by_both"] += 1
            continue
        req = json.loads(row["request_json"])
        cand = {c["service_id"] for c in req["candidates"]}
        sigs, decs = [], []
        for t in ("a", "b"):
            d = parse_decision(labs[t][rid])
            try:
                dd = _to_decision(d) if d else None
                ok = dd is not None and set(dd.selected_services) | {s.service_id for s in dd.workflow_steps} <= cand
                if ok and dd.decision_type == "single" and len(dd.selected_services) != 1:
                    ok = False
                sigs.append(decision_signature(dd) if ok else None)
            except Exception:  # noqa: BLE001
                sigs.append(None)
            decs.append(d)
        if sigs[0] is None or sigs[1] is None:
            stats["unparsed_or_invalid"] += 1
            continue
        if sigs[0] != sigs[1]:
            disagree.append({"id": rid, "a": sigs[0][0], "b": sigs[1][0], "intent": req["intent"][:200]})
            continue
        if index.match(req["intent"]):
            dup_eval += 1
            continue
        key = " ".join(sorted(set(req["intent"].lower().split())))[:300]
        if key in own:
            dup_self += 1
            continue
        own[key] = rid
        try:
            gold = _normalise(decs[0], cand)
        except (TypeError, ValueError):
            invalid += 1
            continue
        row["decision_type"] = gold["decision_type"]
        row["topology"] = None
        row["expected_decision_json"] = json.dumps(gold, ensure_ascii=False)
        row["messages"] = row["messages"][:2] + [{"role": "assistant", "content": row["expected_decision_json"]}]
        row["license"] = "see provenance (post text belongs to its author; linked, not copied)"
        row["source"] = ("MARC round 7: real posted asks (HN / Stack Exchange), real catalog services, decision agreed "
                         "by DeepSeek-V4.1-Flash-1017 and GLM-5.3-Flash (both MIT)")
        p = json.loads(row["provenance_json"])
        p["teachers"] = [TEACHERS["a"][1], TEACHERS["b"][1]]
        row["provenance_json"] = json.dumps(p, ensure_ascii=False)
        kept.append(row)
    random.Random(7).shuffle(kept)
    (out / "distilled_rows_all.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    # Balance: real asks come out mostly abstain (posters' limits are unverifiable on most listings). Too many abstain
    # rows would trade false picks for give-ups, so keep every non-abstain row and at most max_abstain_ratio times
    # as many abstain rows (seeded sample).
    picks = [r for r in kept if r["decision_type"] != "abstain"]
    abst = [r for r in kept if r["decision_type"] == "abstain"]
    abst = abst[: int(max_abstain_ratio * len(picks))]
    train = picks + abst
    random.Random(8).shuffle(train)
    (out / "distilled_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train))
    (out / "disagreements.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in disagree))
    summary = {"requests": len(rows), "agreed_kept": len(kept), "train_rows": len(train),
               "train_modes": collections.Counter(r["decision_type"] for r in train), "max_abstain_ratio": max_abstain_ratio, "disagreed": len(disagree), "dropped_dup_of_avoided": dup_eval,
               "dropped_dup_within": dup_self, "dropped_invalid": invalid, **stats,
               "modes": collections.Counter(r["decision_type"] for r in kept),
               "variants": collections.Counter(json.loads(r["provenance_json"])["variant"] for r in kept),
               "modes_by_variant": {v: collections.Counter(r["decision_type"] for r in kept
                                                           if json.loads(r["provenance_json"])["variant"] == v)
                                    for v in ("natural", "natural_fallback", "none_fits", "one_fits")},
               "sources": collections.Counter(json.loads(r["provenance_json"])["source"] for r in kept),
               "disagreement_modes": collections.Counter(f"{d['a']}|{d['b']}" for d in disagree)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "extract", "build", "label", "finalize"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--catalog", type=Path)
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--teacher", choices=["a", "b"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-abstain-ratio", type=float, default=1.5)
    ap.add_argument("--max-posts", type=int, default=8000)
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    ap.add_argument("--avoid", type=Path, action="append", default=[])
    a = ap.parse_args()
    set_concurrency({"nebius": WORKERS})
    {"collect": lambda: collect(a.out_dir, a.exclude, a.max_posts), "extract": lambda: extract(a.out_dir),
     "build": lambda: build(a.out_dir, a.catalog, a.eval), "label": lambda: label(a.out_dir, a.teacher, a.limit),
     "finalize": lambda: finalize(a.out_dir, a.avoid, a.max_abstain_ratio)}[a.stage]()


if __name__ == "__main__":
    main()
