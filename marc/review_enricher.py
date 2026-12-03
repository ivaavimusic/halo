"""Enrich MARC service candidates with real-world developer reviews, limits, and pricing cliffs.

Uses Firecrawl v2 search (Reddit, Hacker News, GitHub issues, official pricing/rate-limit docs)
and Nebius Token Factory structured extraction to build grounded ``real_world_profile`` entries.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from marc.catalog_builder import _normalize_candidate_signals
from marc.schema import ServiceCandidate

FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search"
STACKOVERFLOW_URL = "https://api.stackexchange.com/2.3/search/advanced"
DEVTO_URL = "https://dev.to/api/articles"
NEBIUS_CHAT_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_EXTRACTOR_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"


def expanded_anchor_services() -> list[ServiceCandidate]:
    """Additional high-signal competing services across DBs, Auth, Hosting, Search, Payments, LLMs."""
    specs = [
        ("saas_turso", "Turso (libSQL)", "turso", "rest", "https://docs.turso.tech",
         "Edge-hosted SQLite/libSQL database with per-tenant database-per-user isolation and embedded replicas.",
         ["Databases & Backend"], ["sqlite", "edge_db", "multi_tenant"], {"type": "api_key", "card_required": False},
         {"model": "freemium_tiered", "unit_cost_usd": 0.0}, {"privacy": "cloud"}),
        ("saas_convex", "Convex", "convex", "rest", "https://docs.convex.dev",
         "TypeScript reactive backend platform with ACID transactions, real-time queries, and built-in cron/actions.",
         ["Databases & Backend"], ["reactive_db", "realtime", "backend_functions"], {"type": "api_key", "card_required": False},
         {"model": "freemium_tiered", "unit_cost_usd": 0.0}, {"privacy": "cloud"}),
        ("saas_upstash", "Upstash Redis", "upstash", "rest", "https://upstash.com/docs",
         "HTTP/REST serverless Redis, rate-limiting, and QStash queue billed per request.",
         ["Databases & Backend"], ["redis", "rate_limiting", "queue"], {"type": "api_key", "card_required": False},
         {"model": "per_request_freemium", "unit_cost_usd": 0.0002}, {"privacy": "cloud"}),
        ("auth_better_auth", "Better Auth", "better-auth", "sdk_oss", "https://www.better-auth.com/docs",
         "Self-hosted TypeScript authentication framework with plugins for 2FA, orgs, RBAC, and zero per-MAU fees.",
         ["Security & Identity"], ["authentication", "rbac", "self_hosted"], {"type": "none", "card_required": False},
         {"model": "free_oss", "unit_cost_usd": 0.0}, {"privacy": "self_hosted"}),
        ("auth_clerk", "Clerk", "clerk", "rest", "https://clerk.com/docs",
         "Managed authentication & prebuilt React/Next UI components with generous free tier up to 10k MAU.",
         ["Security & Identity"], ["authentication", "prebuilt_ui", "orgs"], {"type": "api_key", "card_required": False},
         {"model": "per_mau_freemium", "unit_cost_usd": 0.0, "billing_cliff": "$0.02/MAU over 10k + paid orgs"}, {"privacy": "cloud"}),
        ("auth_auth0", "Auth0", "okta", "rest", "https://auth0.com/docs",
         "Enterprise identity platform supporting SAML/OIDC SSO, RBAC, and custom rules.",
         ["Security & Identity"], ["authentication", "enterprise_sso", "saml"], {"type": "oauth_api_key", "card_required": False},
         {"model": "per_mau_freemium", "unit_cost_usd": 0.0, "billing_cliff": "Expensive B2B SSO tiers"}, {"privacy": "cloud"}),
        ("compute_cloudflare_workers", "Cloudflare Workers", "cloudflare", "rest", "https://developers.cloudflare.com/workers",
         "Global V8 isolate serverless runtime with 128 MB memory limit, R2 storage, D1, and zero cold-start VM overhead.",
         ["Compute & Infrastructure"], ["edge_compute", "serverless", "workers"], {"type": "api_token", "card_required": False},
         {"model": "freemium_requests", "unit_cost_usd": 0.0}, {"privacy": "cloud", "max_memory_mb": 128}),
        ("compute_vercel", "Vercel", "vercel", "rest", "https://vercel.com/docs",
         "Frontend and serverless Next.js hosting platform with preview deployments and Fluid Compute.",
         ["Compute & Infrastructure"], ["frontend_hosting", "serverless"], {"type": "api_token", "card_required": False},
         {"model": "freemium_seat_and_egress", "unit_cost_usd": 0.0, "billing_cliff": "Bandwidth overages & commercial Pro seat"}, {"privacy": "cloud"}),
        ("compute_runpod", "RunPod", "runpod", "rest", "https://docs.runpod.io",
         "On-demand GPU pods and serverless GPU endpoints billed per second across consumer and datacenter GPUs.",
         ["Compute & Infrastructure"], ["gpu_pods", "serverless_gpu"], {"type": "api_key", "card_required": True},
         {"model": "per_hour_gpu", "unit_cost_usd": 1.99}, {"privacy": "cloud"}),
        ("search_exa", "Exa Search", "exa", "rest", "https://docs.exa.ai",
         "Neural/embeddings-based web search API optimized for semantic discovery of technical articles and repos.",
         ["Search & Web"], ["neural_search", "web_contents"], {"type": "api_key", "card_required": False},
         {"model": "credit_per_search", "unit_cost_usd": 0.005}, {"privacy": "cloud"}),
        ("llm_nebius", "Nebius Token Factory", "nebius", "rest", "https://tokenfactory.nebius.com",
         "OpenAI-compatible inference API hosting open-weight LLMs (Qwen3, Gemma, DeepSeek, Nemotron).",
         ["AI & Machine Learning"], ["llm_inference", "synthetic_data"], {"type": "api_key", "card_required": False},
         {"model": "per_token", "unit_cost_usd": 0.0005}, {"privacy": "cloud"}),
        ("llm_openrouter", "OpenRouter", "openrouter", "rest", "https://openrouter.ai/docs",
         "Unified OpenAI-compatible router across hundreds of frontier and open models with fallback routing.",
         ["AI & Machine Learning"], ["llm_router", "multi_model_api"], {"type": "api_key", "card_required": False},
         {"model": "per_token_plus_fee", "unit_cost_usd": 0.002}, {"privacy": "cloud"}),
        ("pay_stripe", "Stripe", "stripe", "rest", "https://docs.stripe.com",
         "Global card, subscription, and checkout payment processor with strict Radar & regional e-mandate checks.",
         ["Commerce & Payments"], ["card_payments", "subscriptions", "invoicing"], {"type": "api_key", "card_required": True},
         {"model": "percent_plus_fixed", "unit_cost_usd": 0.30}, {"privacy": "cloud"}),
        ("pay_polar", "Polar", "polar", "rest", "https://docs.polar.sh",
         "Merchant-of-Record SaaS billing, license keys, and usage-based metering built for developer tools.",
         ["Commerce & Payments"], ["merchant_of_record", "saas_billing", "usage_metering"], {"type": "api_key", "card_required": False},
         {"model": "percent_plus_fixed", "unit_cost_usd": 0.40}, {"privacy": "cloud"}),
        ("email_resend", "Resend", "resend", "rest", "https://resend.com/docs",
         "Developer-first transactional email REST API with React Email templates and 3,000 free emails/month.",
         ["Communication"], ["transactional_email", "smtp_api"], {"type": "api_key", "card_required": False},
         {"model": "freemium_volume", "unit_cost_usd": 0.0}, {"privacy": "cloud"}),
        ("cli_duckdb", "DuckDB CLI", "duckdb", "cli", "duckdb",
         "In-process analytical SQL CLI querying local Parquet/JSONL/CSV files directly with zero cloud spend.",
         ["Databases & Backend"], ["analytics_sql", "parquet_query", "local_etl"], {"type": "none", "card_required": False},
         {"model": "free", "unit_cost_usd": 0.0}, {"privacy": "local_only"}),
    ]
    return [
        ServiceCandidate(
            service_id=sid,
            name=name,
            provider=provider,
            protocol=protocol,
            endpoint_or_command=endpoint,
            description=desc,
            categories=cats,
            capabilities=caps,
            auth=auth,
            pricing=pricing,
            trust={"ratings": [], "verified_identity": True},
            attributes=attrs,
        )
        for sid, name, provider, protocol, endpoint, desc, cats, caps, auth, pricing, attrs in specs
    ]


def firecrawl_search(query: str, api_key: str, limit: int = 4, retries: int = 3) -> list[dict[str, str]]:
    """Run a Firecrawl v2 search query with backoff on HTTP 429."""
    payload = json.dumps({"query": query, "limit": limit}).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            FIRECRAWL_SEARCH_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "MARC-Enricher/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            return data.get("data", {}).get("web", []) or []
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    return []


def hn_algolia_search(query: str, limit: int = 3) -> list[dict[str, str]]:
    """Fetch Hacker News story discussions via Algolia API (no Firecrawl credits)."""
    url = f"{HN_ALGOLIA_URL}?query={urllib.parse.quote(query)}&tags=story&hitsPerPage={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "MARC-Enricher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            hits = json.loads(resp.read().decode("utf-8", "ignore")).get("hits", [])
        return [
            {
                "url": f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                "title": h.get("title") or "",
                "description": f"HN story ({h.get('points', 0)} points, {h.get('num_comments', 0)} comments): {h.get('story_text') or h.get('title') or ''}"[:400],
                "source_channel": "hackernews",
            }
            for h in hits
        ]
    except Exception:
        return []


def stackoverflow_search(service_name: str, limit: int = 3) -> list[dict[str, str]]:
    """Fetch real developer friction/limit questions from Stack Overflow API."""
    q = urllib.parse.quote(f"{service_name} limit")
    url = f"{STACKOVERFLOW_URL}?order=desc&sort=votes&q={q}&site=stackoverflow&pagesize={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "MARC-Enricher/1.0", "Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
            if resp.info().get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            items = json.loads(raw.decode("utf-8", "ignore")).get("items", [])
        return [
            {
                "url": it.get("link") or "",
                "title": it.get("title") or "",
                "description": f"StackOverflow (score={it.get('score', 0)}, answered={it.get('is_answered')}, views={it.get('view_count', 0)}, tags={','.join(it.get('tags', [])[:4])})",
                "source_channel": "stackoverflow",
                "score": it.get("score", 0),
                "is_answered": bool(it.get("is_answered")),
            }
            for it in items
        ]
    except Exception:
        return []


def devto_search(service_name: str, limit: int = 3) -> list[dict[str, str]]:
    """Fetch developer tutorials & migration/review articles from Dev.to JSON API."""
    tag = "".join(ch for ch in service_name.lower().split()[0] if ch.isalnum())
    if not tag:
        return []
    url = f"{DEVTO_URL}?tag={urllib.parse.quote(tag)}&per_page={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "MARC-Enricher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            articles = json.loads(resp.read().decode("utf-8", "ignore"))
        return [
            {
                "url": a.get("url") or "",
                "title": a.get("title") or "",
                "description": f"Dev.to ({a.get('positive_reactions_count', 0)} reactions, {a.get('comments_count', 0)} comments): {a.get('description') or ''}"[:400],
                "source_channel": "devto",
            }
            for a in articles
            if isinstance(a, dict)
        ]
    except Exception:
        return []


def summarize_profile_with_nebius(
    service: ServiceCandidate,
    hits: list[dict[str, str]],
    nebius_key: str,
    model: str = DEFAULT_EXTRACTOR_MODEL,
) -> dict[str, Any]:
    """Extract structured multi-reviewer pros/cons/sentiments/ratings grounded in evidence."""
    evidence_text = "\n".join(
        f"- [{h.get('source_channel', 'web')}] [{h.get('title', '')}] ({h.get('url', '')}): {h.get('description', '')}"
        for h in hits
    )
    prompt = (
        f"You are extracting factual multi-source reviews & limitations for '{service.name}' ({service.protocol}).\n"
        "Use ONLY the search snippets below. Do NOT invent numbers or claims not in the snippets.\n"
        "Return strict JSON with keys:\n"
        '  "best_for": [short strings],\n'
        '  "known_limitations": [short strings],\n'
        '  "pricing_cliffs": [short strings],\n'
        '  "rate_limits": [short strings],\n'
        '  "auth_geo_gotchas": [short strings],\n'
        '  "user_reviews": [{"source": "reddit|hn|producthunt|g2|alternativeto|docs", "sentiment": "positive|mixed|negative", "summary": "..."}],\n'
        '  "sentiment_score_1_to_5": float or null,\n'
        '  "review_platform_score_1_to_5": float or null\n'
        f"\nSnippets:\n{evidence_text}"
    )
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 700,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        NEBIUS_CHAT_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {nebius_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode("utf-8", "ignore"))
    content = raw["choices"][0]["message"]["content"]
    profile = json.loads(content)
    profile["source_urls"] = [h.get("url", "") for h in hits if h.get("url")]
    return profile


def enrich_anchor_service(service: ServiceCandidate, firecrawl_key: str, nebius_key: str) -> ServiceCandidate:
    """Query Firecrawl (Reddit, ProductHunt/G2/AlternativeTo, docs) + HN + StackOverflow + Dev.to."""
    so_hits = stackoverflow_search(service.name, limit=3)
    devto_hits = devto_search(service.name, limit=2)

    if service.real_world_profile:
        profile = dict(service.real_world_profile)
        profile["stackoverflow_issues"] = [
            {"title": h["title"], "url": h["url"], "score": h.get("score", 0), "answered": h.get("is_answered", False)}
            for h in so_hits
        ]
        profile["devto_articles"] = [{"title": h["title"], "url": h["url"]} for h in devto_hits]
        urls = list(profile.get("source_urls", []))
        urls.extend(h["url"] for h in so_hits + devto_hits if h.get("url") and h["url"] not in urls)
        profile["source_urls"] = urls
        service.real_world_profile = profile
        if so_hits:
            answered_ratio = sum(1 for h in so_hits if h.get("is_answered")) / len(so_hits)
            ratings = [r for r in service.trust.get("ratings", []) if r.get("source") != "stackoverflow_support"]
            ratings.append(
                {
                    "source": "stackoverflow_support",
                    "score": round(3.0 + 2.0 * answered_ratio, 2),
                    "scale_max": 5.0,
                    "count": len(so_hits),
                    "verified": True,
                    "freshness_days": 30,
                }
            )
            service.trust["ratings"] = ratings
        return service

    q_dev = f"{service.name} limitations drawbacks pricing rate limits site:reddit.com OR docs"
    q_reviews = f"{service.name} reviews pros cons rating site:producthunt.com OR site:g2.com OR site:alternativeto.net OR site:trustpilot.com"
    dev_hits = [{**h, "source_channel": "reddit_docs"} for h in firecrawl_search(q_dev, firecrawl_key, limit=3)]
    time.sleep(1.2)
    rev_hits = [{**h, "source_channel": "review_platforms"} for h in firecrawl_search(q_reviews, firecrawl_key, limit=3)]
    hn_hits = hn_algolia_search(f"{service.name} pricing OR drawbacks OR review", limit=2)

    hits = dev_hits + rev_hits + hn_hits + so_hits + devto_hits
    if not hits:
        return service

    profile = summarize_profile_with_nebius(service, hits, nebius_key)
    dev_score = profile.pop("sentiment_score_1_to_5", None)
    plat_score = profile.pop("review_platform_score_1_to_5", None)
    profile["stackoverflow_issues"] = [
        {"title": h["title"], "url": h["url"], "score": h.get("score", 0), "answered": h.get("is_answered", False)}
        for h in so_hits
    ]
    profile["devto_articles"] = [{"title": h["title"], "url": h["url"]} for h in devto_hits]
    service.real_world_profile = profile

    ratings = [
        r for r in service.trust.get("ratings", [])
        if r.get("source") not in ("dev_reviews_firecrawl", "producthunt_g2_reviews", "stackoverflow_support")
    ]
    if isinstance(dev_score, (int, float)) and 1.0 <= float(dev_score) <= 5.0:
        ratings.append(
            {
                "source": "dev_reviews_firecrawl",
                "score": round(float(dev_score), 2),
                "scale_max": 5.0,
                "count": len(dev_hits) + len(hn_hits),
                "verified": False,
                "freshness_days": 30,
            }
        )
    if isinstance(plat_score, (int, float)) and 1.0 <= float(plat_score) <= 5.0:
        ratings.append(
            {
                "source": "producthunt_g2_reviews",
                "score": round(float(plat_score), 2),
                "scale_max": 5.0,
                "count": len(rev_hits),
                "verified": True,
                "freshness_days": 30,
            }
        )
    if so_hits:
        answered_ratio = sum(1 for h in so_hits if h.get("is_answered")) / len(so_hits)
        ratings.append(
            {
                "source": "stackoverflow_support",
                "score": round(3.0 + 2.0 * answered_ratio, 2),
                "scale_max": 5.0,
                "count": len(so_hits),
                "verified": True,
                "freshness_days": 30,
            }
        )
    service.trust["ratings"] = ratings
    return service


def run_enrichment(
    raw_catalog_path: Path,
    out_path: Path,
    max_anchors: int = 35,
    workers: int = 1,
    reuse_profiles_from: Path | None = None,
) -> dict[str, int]:
    """Build the enriched catalog from the raw catalog alone, then enrich up to ``max_anchors`` anchors.

    The output is never read back as input: an earlier version merged ``out_path`` into the
    catalog, so every run carried forward rows from older raw catalogs (6,234 raw became 10,134).
    ``reuse_profiles_from`` copies already-paid-for ``real_world_profile`` and ratings onto
    services that are still in the raw catalog, and adds nothing else.
    """
    by_id: dict[str, ServiceCandidate] = {}
    with raw_catalog_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                by_id[d["service_id"]] = ServiceCandidate(**d)

    for extra in expanded_anchor_services():
        by_id.setdefault(extra.service_id, extra)

    reused = 0
    if reuse_profiles_from is not None and reuse_profiles_from.exists():
        with reuse_profiles_from.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                cand = by_id.get(d["service_id"])
                if cand is None or not d.get("real_world_profile"):
                    continue
                cand.real_world_profile = d["real_world_profile"]
                cand.trust["ratings"] = d.get("trust", {}).get("ratings", cand.trust.get("ratings", []))
                for key in ("reputation_signals", "developer_friction_signals", "review_status"):
                    cand.trust.pop(key, None)
                reused += 1

    anchor_ids = [
        sid for sid in by_id
        if sid.startswith(("saas_", "auth_", "compute_", "search_", "llm_", "pay_", "email_", "cli_", "local_", "opencommerce", "sec_", "comm_", "defi_"))
        and "stackoverflow_issues" not in (by_id[sid].real_world_profile or {})
    ][:max_anchors]

    if anchor_ids:
        firecrawl_key = os.environ["FIRECRAWL_API_KEY"]
        nebius_key = os.environ["NEBIUS_API_KEY"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(enrich_anchor_service, by_id[sid], firecrawl_key, nebius_key): sid for sid in anchor_ids}
            for fut in as_completed(futs):
                sid = futs[fut]
                try:
                    by_id[sid] = fut.result()
                except Exception as exc:
                    print(f"[warn] enrich {sid} failed: {exc}")
                time.sleep(1.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for cand in by_id.values():
            cand = _normalize_candidate_signals(cand)
            fh.write(json.dumps(cand.to_dict(), ensure_ascii=False) + "\n")

    return {
        "total_services": len(by_id),
        "profiles_reused": reused,
        "anchors_attempted": len(anchor_ids),
        "with_real_world_profile": sum(1 for c in by_id.values() if c.real_world_profile),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich MARC catalog anchors with Firecrawl reviews.")
    parser.add_argument("--in", dest="inp", default="data/catalog/raw_catalog.jsonl")
    parser.add_argument("--out", default="data/catalog/enriched_catalog.jsonl")
    parser.add_argument("--max-anchors", type=int, default=35)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse-profiles-from", default="", help="earlier enriched catalog whose profiles to keep")
    args = parser.parse_args()
    stats = run_enrichment(
        Path(args.inp),
        Path(args.out),
        max_anchors=args.max_anchors,
        workers=args.workers,
        reuse_profiles_from=Path(args.reuse_profiles_from) if args.reuse_profiles_from else None,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
