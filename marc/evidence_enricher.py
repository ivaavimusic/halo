"""Grounded real-world evidence profiles for catalog brands (pricing, reviews, status, community).

One Firecrawl search per brand (2 credits at limit 5), plus free statuspage.io and HN Algolia
lookups. An open-weight model extracts fields from the search snippets, then a code check keeps a
number only if it appears verbatim in the snippet of the URL it cites. Every field carries its
source URL and ``observed_at``; a field with no evidence goes in ``missing`` (missing is not negative).

The profile is attached to every catalog service of the brand under ``real_world_profile.evidence``.
Raw search results are cached under ``--cache-dir`` so a rerun never pays twice.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from marc.llm_clients import SpendCapReached, SpendLedger, chat, parse_json_object

FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
FIRECRAWL_CREDITS_URL = "https://api.firecrawl.dev/v2/team/credit-usage"
HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search"
EXTRACTOR = ("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507")
EVIDENCE_VERSION = "evidence-v1"
USER_AGENT = "MARC-Evidence/1.0"

# Hosts that say nothing about the brand itself.
GENERIC_HOSTS = {
    "github.com", "raw.githubusercontent.com", "openrouter.ai", "api.apis.guru", "developers.google.com",
    "huggingface.co", "npmjs.com", "www.npmjs.com", "smithery.ai", "zapier.com", "n8n.io", "pipedream.com",
    "rapidapi.com", "docs.google.com", "example.invalid",
}
REVIEW_PLATFORMS = {
    "g2.com": "g2", "capterra.com": "capterra", "trustpilot.com": "trustpilot", "producthunt.com": "producthunt",
    "trustradius.com": "trustradius", "getapp.com": "getapp", "softwareadvice.com": "softwareadvice",
    "gartner.com": "gartner_peer_insights", "alternativeto.net": "alternativeto",
}
# Sources whose brands are worth a paid search, in priority order. MCP servers, x402 endpoints and
# GitHub agent repos are left without paid evidence on purpose: sparse evidence is the realistic case.
PRIORITY_SOURCES = [None, "zapier", "openrouter_models", "apis.guru", "apis-guru-graphql", "public-apis", "n8n", "pipedream"]
REQUESTED_BRANDS = {
    "digitalocean", "hetzner", "vercel", "railway", "uniswap", "hyperliquid", "doppler", "meteora", "jupiter",
    "streamflow", "render", "runpod", "vastai", "lambdacloud", "twilio", "stripe",
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def brand_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _host(url: str) -> str:
    try:
        return (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def _registrable(host: str) -> str:
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def domain_matches_brand(domain: str, name: str) -> bool:
    """True if the domain's stem and the brand name share a 4+ letter prefix (cloudflare.com ~ Cloudflare
    Workers), so a product hosted on its parent's domain (Firebase on google.com) gets no domain signals."""
    stem = brand_key(domain.split(".")[0]) if domain else ""
    key = brand_key(name)
    if len(stem) < 3 or not key:
        return False
    n = min(len(stem), len(key), 4)
    return stem[:n] == key[:n] or stem in key or key in stem


@dataclass
class Brand:
    key: str
    name: str
    domain: str
    category: str
    service_ids: list[str] = field(default_factory=list)
    priority: int = 99


def select_brands(catalog: list[dict[str, Any]]) -> list[Brand]:
    """Group catalog services into brands and order them by priority (requested, curated, then sources)."""
    brands: dict[str, Brand] = {}
    for row in catalog:
        src = row.get("attributes", {}).get("source_registry")
        if src not in PRIORITY_SOURCES:
            continue
        if src in ("apis.guru", "public-apis"):
            name = row["provider"] if src == "apis.guru" else row["name"]
        elif src == "openrouter_models":
            name = row["provider"]
        else:
            name = row["name"]
        key = brand_key(name)
        if not key:
            continue
        host = _host(row.get("endpoint_or_command", ""))
        domain = "" if host in GENERIC_HOSTS or host.endswith(".github.io") else _registrable(host)
        if src == "apis.guru":
            domain = row["provider"]
        b = brands.get(key)
        if b is None:
            prio = 0 if key in REQUESTED_BRANDS else 1 + PRIORITY_SOURCES.index(src)
            b = brands[key] = Brand(key=key, name=name, domain=domain, category=(row.get("categories") or [""])[0], priority=prio)
        b.service_ids.append(row["service_id"])
        b.domain = b.domain or domain
    # Fan out to services of other sources that share the brand (n8n/pipedream/MCP rows of the same SaaS).
    for row in catalog:
        key = brand_key(row["name"])
        if key in brands and row["service_id"] not in brands[key].service_ids:
            brands[key].service_ids.append(row["service_id"])
    return sorted(brands.values(), key=lambda b: (b.priority, -len(b.service_ids), b.key))


def firecrawl_credits(api_key: str) -> int:
    req = urllib.request.Request(FIRECRAWL_CREDITS_URL, headers={"Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(json.loads(resp.read())["data"]["remainingCredits"])


def firecrawl_search(query: str, api_key: str, limit: int = 5, retries: int = 2) -> tuple[list[dict[str, Any]], int]:
    """Return (web results, credits used). At most ``retries`` retries on 429."""
    payload = json.dumps({"query": query, "limit": limit}).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            FIRECRAWL_SEARCH_URL,
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
            return (data.get("data") or {}).get("web") or [], int(data.get("creditsUsed") or 0)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                time.sleep(5.0 * (attempt + 1))
                continue
            raise
    return [], 0


DOMAIN_RE = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")


def is_public_host(host: str) -> bool:
    """True only for a DNS name whose every resolved address is a public unicast address.

    Catalog domains come from public registries and are untrusted: without this check a listing could
    point the status probe at localhost, a private network or a cloud metadata address (SSRF).
    """
    host = (host or "").lower().rstrip(".")
    if not DOMAIN_RE.fullmatch(host) or host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False
    try:
        ipaddress.ip_address(host)
        return False  # IP literals are never a brand domain
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, OSError):
        return False
    addrs = {info[4][0] for info in infos}
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%", 1)[0])
        if not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return bool(addrs)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so a public host cannot bounce the probe to an internal one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def statuspage_lookup(domain: str, name: str) -> dict[str, Any] | None:
    """Probe the public statuspage.io JSON of a domain (free). None when there is none.

    The page must name the brand: a brand documented on a shared host (gitbook.io, google.com)
    must not inherit that host's status.
    """
    domain = (domain or "").lower()
    if not DOMAIN_RE.fullmatch(domain):
        return None
    for url in (f"https://status.{domain}/api/v2/summary.json", f"https://{domain.split('.')[0]}.statuspage.io/api/v2/summary.json"):
        if not is_public_host(_host(url)):
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with _NO_REDIRECT_OPENER.open(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            continue
        status = data.get("status") or {}
        page_key = brand_key((data.get("page") or {}).get("name") or "")
        name_key = brand_key(name)
        if "indicator" not in status or not page_key or not (page_key in name_key or name_key.startswith(page_key[:5])):
            continue
        comps = data.get("components") or []
        degraded = [c.get("name") for c in comps if c.get("status") not in (None, "operational") and not c.get("group")]
        return {
            "page_url": url.replace("/api/v2/summary.json", ""),
            "indicator": status.get("indicator"),
            "description": status.get("description"),
            "components_total": len([c for c in comps if not c.get("group")]),
            "components_not_operational": degraded[:5],
            "open_incidents": len(data.get("incidents") or []),
            "observed_at": now_iso(),
        }
    return None


def hn_mentions(domain: str) -> dict[str, Any] | None:
    """Count HN stories that link to the brand's own domain (free). A popularity signal, not reputation.

    Matching on the domain avoids name collisions ("Render", "Slack", "Modal" are common words).
    No domain, no signal: the field is then missing, not zero.
    """
    if not domain:
        return None
    q = urllib.parse.urlencode({"query": domain, "tags": "story", "restrictSearchableAttributes": "url", "hitsPerPage": 5})
    try:
        req = urllib.request.Request(f"{HN_SEARCH_URL}?{q}", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    hits = [h for h in data.get("hits") or [] if _registrable(_host(h.get("url") or "")) == _registrable(domain)]
    return {
        "source": "hackernews_algolia",
        "stories_linking_domain": int(data.get("nbHits") or 0),
        "top_story_points": max((int(h.get("points") or 0) for h in hits), default=0),
        "top_story_url": f"https://news.ycombinator.com/item?id={hits[0]['objectID']}" if hits else None,
        "observed_at": now_iso(),
    }


EXTRACT_PROMPT = """You extract facts about the product "{name}" ({category}; site: {domain}) from web search snippets.
Use ONLY the snippets. Never guess. If a snippet is about a different product with a similar name, ignore it.
Return JSON with exactly these keys:
{{
 "is_about_product": true|false,
 "pricing": {{"summary": str|null, "free_tier": true|false|null, "lowest_listed_price_usd": number|null, "billing_unit": str|null, "source_url": str|null}},
 "reviews": [{{"platform": str, "score": number, "scale_max": number, "count": integer|null, "url": str}}],
 "known_limitations": [{{"text": str, "source_url": str}}],
 "docs_url": str|null
}}
Rules: a review is an AGGREGATE rating of the product (e.g. "4.2/5 (404)", "rated 4.8 stars by 9 reviews"), never one
reviewer's stars; copy numbers exactly as written; "lowest_listed_price_usd" is the lowest paid plan or per-unit price shown, in dollars, never a percentage
or a contract total;
"known_limitations" are concrete limits or recurring complaints (rate limits, quotas, support, billing), one line each;
"url"/"source_url" must be one of the snippet URLs.

Snippets:
{snippets}"""


def _snippet_text(hit: dict[str, Any]) -> str:
    return f"{hit.get('title') or ''} {hit.get('description') or ''}"


def _num_variants(value: float) -> list[str]:
    if float(value).is_integer():
        v = int(value)
        return [f"{v:,}", str(v), f"{v}.0"]
    return [f"{value:g}", f"{value:g}".replace(".", ",")]


def _num_in(text: str, value: float) -> bool:
    """True if ``value`` is written in ``text`` as a standalone number (4.8, 4,8, 1,234 or 1234)."""
    return any(re.search(rf"(?<![\d.,]){re.escape(c)}(?![\d])", text) for c in _num_variants(value))


def _price_in(text: str, value: float) -> bool:
    """True if ``value`` is written as a USD amount ($5, $0.0083, 5 USD), never as a percentage."""
    for c in _num_variants(value):
        c = re.escape(c)
        if re.search(rf"(?:\$|US\$|USD\s?)\s?{c}(?![\d%])", text) or re.search(rf"(?<![\d.,]){c}\s?(?:USD|usd)\b", text):
            return True
    return False


def _rating_in(text: str, score: float, scale: float) -> bool:
    """True if ``score`` is written as an aggregate rating, not as one reviewer's stars.

    Accepts "4.2/5", "4.8 out of 5", "rated 4.8 stars", "TrustScore 4.1", "4.6 stars", Capterra's
    "4.8 (4)", Product Hunt's "5.0•67 reviews" and Trustpilot's "4-star rating". Rejects the per-review
    alt text review sites print ("![Rated 1 out of 5 stars]").
    """
    sc = "|".join(re.escape(c) for c in _num_variants(score))
    sm = "|".join(re.escape(c) for c in _num_variants(scale))
    patterns = [
        rf"(?<![\d.,])(?:{sc})\s?/\s?(?:{sm})(?![\d])",
        rf"(?<![\d.,])(?:{sc})\s+out of\s+(?:{sm})(?![\d])",
        rf"rated\s+(?:{sc})\s+stars?",
        rf"trustscore\s*(?:{sc})(?![\d])",
        rf"(?<![\d.,])(?:{sc})\s+stars?\b",
        rf"(?<![\d.,])(?:{sc})\s?\(\d[\d,]*\)",
        rf"(?<![\d.,])\[?(?:{sc})\]?(?:\([^)]*\))?\s*[•·]\s*\[?\d[\d,.]*k?\s+reviews?",
        rf"(?<![\d.,])(?:{sc})-star rating",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            if "![rated" in text[max(0, m.start() - 8) : m.start()].lower():
                continue
            return True
    return False


def _mostly_quoted(claim: str, text: str, min_overlap: float = 0.6) -> bool:
    """True if most words of ``claim`` occur in ``text`` (guards against paraphrase that adds claims)."""
    words = re.findall(r"[a-z0-9$.]+", claim.lower())
    if not words:
        return False
    hay = set(re.findall(r"[a-z0-9$.]+", text.lower()))
    return sum(w in hay for w in words) / len(words) >= min_overlap


def source_type(url: str, brand_domain: str) -> str:
    host = _host(url)
    reg = _registrable(host)
    if brand_domain and reg == _registrable(brand_domain):
        return "official"
    if reg in REVIEW_PLATFORMS:
        return "review_platform"
    if reg in {"reddit.com", "ycombinator.com", "quora.com", "stackoverflow.com", "stackexchange.com", "dev.to", "x.com", "twitter.com"}:
        return "forum"
    return "third_party"


def ground_profile(
    extracted: dict[str, Any], hits: list[dict[str, Any]], observed_at: str, brand_domain: str = ""
) -> tuple[dict[str, Any], dict[str, int]]:
    """Keep only extracted fields whose numbers appear, in the right form, in the snippet they cite."""
    by_url = {h.get("url"): _snippet_text(h) for h in hits if h.get("url")}
    dropped = {"reviews": 0, "price": 0, "issues": 0}
    reviews: list[dict[str, Any]] = []
    for r in extracted.get("reviews") or []:
        url = r.get("url")
        text = by_url.get(url)
        try:
            score = float(r.get("score"))
            scale = float(r.get("scale_max") or 5)
        except (TypeError, ValueError):
            dropped["reviews"] += 1
            continue
        platform = REVIEW_PLATFORMS.get(_registrable(_host(url or "")))
        if (
            text is None or platform is None or any(x["url"] == url for x in reviews)
            or not (0 < score <= scale <= 100) or not _rating_in(text, score, scale)
        ):
            dropped["reviews"] += 1
            continue
        count = r.get("count")
        count = int(count) if isinstance(count, (int, float)) and count > 0 and _num_in(text, float(count)) else None
        reviews.append({"platform": platform, "score": score, "scale_max": scale, "count": count, "url": url, "observed_at": observed_at})

    raw_pricing = extracted.get("pricing") or {}
    src = raw_pricing.get("source_url") if raw_pricing.get("source_url") in by_url else None
    pricing: dict[str, Any] | None = None
    if src is not None:
        price = raw_pricing.get("lowest_listed_price_usd")
        if isinstance(price, (int, float)) and not _price_in(by_url[src], float(price)):
            dropped["price"] += 1
            price = None
        free = raw_pricing.get("free_tier")
        pricing = {
            "excerpt": re.sub(r"\s+", " ", by_url[src])[:280],
            "free_tier": free if isinstance(free, bool) else None,
            "lowest_listed_price_usd": price if isinstance(price, (int, float)) else None,
            "billing_unit": raw_pricing.get("billing_unit") if isinstance(raw_pricing.get("billing_unit"), str) else None,
            "source_url": src,
            "source_type": source_type(src, brand_domain),
            "observed_at": observed_at,
        }

    issues = []
    for lim in extracted.get("known_limitations") or []:
        if (
            isinstance(lim, dict) and lim.get("source_url") in by_url and lim.get("text")
            and _mostly_quoted(str(lim["text"]), by_url[lim["source_url"]])
        ):
            issues.append({
                "text": str(lim["text"])[:200],
                "source_url": lim["source_url"],
                "source_type": source_type(lim["source_url"], brand_domain),
                "observed_at": observed_at,
            })
        else:
            dropped["issues"] += 1
    docs = extracted.get("docs_url") if extracted.get("docs_url") in by_url else None
    return {"pricing": pricing, "reviews": reviews, "reported_issues": issues[:4], "docs_url": docs}, dropped


def enrich_brand(brand: Brand, fc_key: str, ledger: SpendLedger, cache_dir: Path) -> dict[str, Any]:
    own_domain = brand.domain if domain_matches_brand(brand.domain, brand.name) else ""
    cache = cache_dir / f"{brand.key}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        hits, credits, observed_at = cached["hits"], 0, cached["observed_at"]
    else:
        site = f" {own_domain}" if own_domain else ""
        query = f"{brand.name}{site} pricing reviews"
        hits, credits = firecrawl_search(query, fc_key)
        observed_at = now_iso()
        cache.write_text(json.dumps({"query": query, "observed_at": observed_at, "hits": hits}))

    status = statuspage_lookup(own_domain, brand.name)
    hn = hn_mentions(own_domain)
    profile: dict[str, Any] = {"pricing": None, "reviews": [], "reported_issues": [], "docs_url": None}
    dropped: dict[str, int] = {}
    about = None
    if hits:
        snippets = "\n".join(f"- URL: {h.get('url')}\n  {_snippet_text(h)[:600]}" for h in hits)
        prompt = EXTRACT_PROMPT.format(name=brand.name, category=brand.category or "software", domain=brand.domain or "unknown", snippets=snippets)
        content, _ = chat(*EXTRACTOR, [{"role": "user", "content": prompt}], ledger, max_tokens=700, temperature=0.0, tag=f"extract:{brand.key}")
        extracted = parse_json_object(content)
        about = bool(extracted.get("is_about_product", True))
        if about:
            profile, dropped = ground_profile(extracted, hits, observed_at, brand.domain)

    evidence = {
        "version": EVIDENCE_VERSION,
        "brand": brand.name,
        "observed_at": observed_at,
        "pricing": profile["pricing"],
        "reviews": profile["reviews"],
        "reported_issues": profile["reported_issues"],
        "docs_url": profile["docs_url"],
        "status_page": status,
        "community": hn,
        "search_urls": [h.get("url") for h in hits],
        "extractor": {"provider": EXTRACTOR[0], "model": EXTRACTOR[1]},
    }
    evidence["missing"] = [
        k for k, v in (("pricing", profile["pricing"]), ("reviews", profile["reviews"]), ("status_page", status))
        if not v
    ]
    return {"brand": brand.key, "evidence": evidence, "credits": credits, "dropped": dropped, "about_product": about}


def attach_evidence(catalog: list[dict[str, Any]], results: dict[str, dict[str, Any]], brands: list[Brand]) -> int:
    """Write each brand's evidence onto its services. Returns the number of services touched."""
    owner = {sid: b.key for b in brands for sid in b.service_ids}
    touched = 0
    for row in catalog:
        key = owner.get(row["service_id"])
        if key in results:
            row.setdefault("real_world_profile", {})["evidence"] = results[key]["evidence"]
            touched += 1
    return touched


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach grounded real-world evidence to catalog brands.")
    parser.add_argument("--catalog", default="data/catalog/enriched_catalog.jsonl")
    parser.add_argument("--out", default="data/catalog/enriched_catalog.jsonl")
    parser.add_argument("--results", default="data/evidence/brand_evidence.jsonl")
    parser.add_argument("--cache-dir", default="data/evidence/search_cache")
    parser.add_argument("--ledger", default="data/spend/ledger.jsonl")
    parser.add_argument("--max-brands", type=int, required=True)
    parser.add_argument("--credit-cap", type=int, required=True, help="stop once this many Firecrawl credits are used in this run")
    parser.add_argument("--nebius-cap-usd", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    fc_key = os.environ["FIRECRAWL_API_KEY"]
    catalog = [json.loads(line) for line in Path(args.catalog).open(encoding="utf-8") if line.strip()]
    brands = select_brands(catalog)
    results_path = Path(args.results)
    results: dict[str, dict[str, Any]] = {}
    if results_path.exists():
        for line in results_path.open(encoding="utf-8"):
            rec = json.loads(line)
            results[rec["brand"]] = rec
    todo = [b for b in brands if b.key not in results][: args.max_brands]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ledger = SpendLedger(Path(args.ledger), caps_usd={"nebius": args.nebius_cap_usd})
    start_credits = firecrawl_credits(fc_key)
    print(json.dumps({"brands_total": len(brands), "already_done": len(results), "this_run": len(todo), "firecrawl_credits": start_credits}))

    used = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, results_path.open("a", encoding="utf-8") as out_fh:
        pending = {}
        queue = list(todo)
        while queue or pending:
            while queue and len(pending) < args.workers and used + 2 * (len(pending) + 1) <= args.credit_cap:
                b = queue.pop(0)
                pending[pool.submit(enrich_brand, b, fc_key, ledger, cache_dir)] = b
            if not pending:
                break
            done = next(as_completed(pending))
            b = pending.pop(done)
            try:
                rec = done.result()
            except SpendCapReached as exc:
                print(f"[stop] {exc}")
                queue.clear()
                continue
            except Exception as exc:  # one brand failing must not stop the run
                print(f"[warn] {b.key}: {exc}")
                continue
            used += rec["credits"]
            results[b.key] = rec
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()

    touched = attach_evidence(catalog, results, brands)
    with Path(args.out).open("w", encoding="utf-8") as fh:
        for row in catalog:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "brands_done_total": len(results),
        "services_with_evidence": touched,
        "firecrawl_credits_used_this_run": used,
        "firecrawl_credits_now": firecrawl_credits(fc_key),
        "llm_spend": ledger.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
