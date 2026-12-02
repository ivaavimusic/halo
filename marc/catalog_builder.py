"""Multi-protocol service catalog builder for MARC.

Collects and normalizes service candidates across x402 marketplaces, MCP directories,
OpenAPI / public REST directories, OpenCommerce, developer SaaS stacks, and local
CLIs into the protocol-agnostic ``ServiceCandidate`` schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from marc.schema import ServiceCandidate

USER_AGENT = "Mozilla/5.0 (compatible; MARC-CatalogBuilder/1.0)"
BAZAAR_URL = "https://api.cdp.coinbase.com/platform/v2/x402/discovery/resources"
X402_LAYER_URL = "https://api.x402layer.cc/api/marketplace"
SMITHERY_URL = "https://registry.smithery.ai/servers"
HF_MODELS_URL = "https://huggingface.co/api/models"
APIS_GURU_URL = "https://api.apis.guru/v2/list.json"
PUBLIC_APIS_URL = "https://raw.githubusercontent.com/public-apis/public-apis/master/README.md"
OFFICIAL_MCP_URL = "https://raw.githubusercontent.com/modelcontextprotocol/servers/main/README.md"
AWESOME_MCP_URL = "https://raw.githubusercontent.com/punkpeye/awesome-mcp-servers/main/README.md"


def _fetch_text(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "ignore")


def _fetch_json(url: str, timeout: int = 25) -> Any:
    return json.loads(_fetch_text(url, timeout=timeout))


def _make_id(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _clean_md_cell(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"`([^`]+)`", r"\1", text).strip()


def parse_public_apis_markdown(markdown: str) -> list[ServiceCandidate]:
    """Parse markdown tables from public-apis/public-apis README."""
    results: list[ServiceCandidate] = []
    category = "General"
    seen_urls: set[str] = set()

    for line in markdown.splitlines():
        if line.startswith("### "):
            category = re.sub(r"<[^>]+>", "", line[4:]).strip()
            continue
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 5:
            continue
        match = re.search(r"\[([^\]]+)\]\((https?://[^)\s]+)", parts[0])
        if not match:
            continue
        name, url = match.group(1).strip(), match.group(2).strip()
        if url in seen_urls or "APILayer" in category:
            continue
        seen_urls.add(url)

        desc = _clean_md_cell(parts[1])
        auth_raw = _clean_md_cell(parts[2]).lower()
        https_raw = _clean_md_cell(parts[3]).lower()
        cors_raw = _clean_md_cell(parts[4]).lower()
        auth_type = "none" if auth_raw in ("no", "none", "") else auth_raw
        domain = urllib.parse.urlparse(url).netloc or name.lower()

        results.append(
            ServiceCandidate(
                service_id=_make_id("rest", url),
                name=name,
                provider=domain,
                protocol="rest",
                endpoint_or_command=url,
                description=desc,
                categories=[category],
                capabilities=[category.lower(), "http_api"],
                auth={"type": auth_type, "card_required": False, "https": https_raw == "yes"},
                pricing={"model": "freemium" if auth_type != "none" else "free", "unit_cost_usd": 0.0},
                trust={"ratings": [], "verified_identity": https_raw == "yes"},
                attributes={"cors": cors_raw, "source_registry": "public-apis", "privacy": "cloud"},
            )
        )
    return results


def parse_awesome_mcp_markdown(markdown: str, limit: int = 1500) -> list[ServiceCandidate]:
    """Parse MCP server entries from awesome-mcp-servers / modelcontextprotocol READMEs."""
    results: list[ServiceCandidate] = []
    category = "MCP"
    seen: set[str] = set()

    for line in markdown.splitlines():
        if line.startswith("### ") or line.startswith("## "):
            heading = re.sub(r"<[^>]+>", "", line.lstrip("# ")).strip()
            heading = re.sub(r"^[^\w]+", "", heading).strip()
            if heading:
                category = heading
            continue
        if not line.lstrip().startswith(("- ", "* ")):
            continue
        match = re.match(r"^\s*[-*]\s+(?:\*\*\[|\[)([^\]]+)\]\((https?://[^)\s]+)\)(.*)$", line)
        if not match:
            continue
        name, url, rest = match.group(1).strip(), match.group(2).strip(), match.group(3)
        if url in seen or "glama.ai/mcp/servers" in url and name.endswith("MCP server"):
            continue
        desc = re.sub(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", "", rest)
        desc = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", desc)
        desc = re.sub(r"\s+", " ", _clean_md_cell(desc)).lstrip(" -–—:").strip()
        if len(desc) < 12:
            continue
        seen.add(url)

        provider = name.split("/")[0] if "/" in name else urllib.parse.urlparse(url).netloc
        transport = "remote_http" if "cloud" in rest.lower() or "http" in rest.lower() else "stdio"
        results.append(
            ServiceCandidate(
                service_id=_make_id("mcp", url),
                name=name,
                provider=provider,
                protocol="mcp",
                endpoint_or_command=url,
                description=desc,
                categories=[category],
                capabilities=["mcp_tool", category.lower()],
                auth={"type": "local_or_env" if transport == "stdio" else "api_key_or_oauth", "card_required": False},
                pricing={"model": "open_source_or_byok", "unit_cost_usd": 0.0},
                trust={"ratings": [], "verified_identity": "github.com/modelcontextprotocol" in url},
                attributes={"transport": transport, "source_registry": "mcp-directory", "privacy": "local_or_byok"},
            )
        )
        if len(results) >= limit:
            break
    return results


def parse_apis_guru_catalog(data: dict[str, Any], limit: int = 1200) -> list[ServiceCandidate]:
    """Convert APIs.guru OpenAPI entries into ServiceCandidate objects."""
    results: list[ServiceCandidate] = []
    for api_key, entry in data.items():
        preferred = entry.get("preferred")
        versions = entry.get("versions", {})
        spec = versions.get(preferred) or (next(iter(versions.values()), None) if versions else None)
        if not spec:
            continue
        info = spec.get("info", {})
        title = (info.get("title") or api_key).strip()
        desc = re.sub(r"\s+", " ", (info.get("description") or "").strip())[:500]
        if len(desc) < 15:
            continue
        categories = info.get("x-apisguru-categories") or ["developer_tools"]
        provider = info.get("x-providerName") or api_key.split(":")[0]
        spec_url = spec.get("swaggerUrl") or spec.get("link") or ""

        results.append(
            ServiceCandidate(
                service_id=_make_id("openapi", api_key),
                name=title,
                provider=provider,
                protocol="rest",
                endpoint_or_command=spec_url,
                description=desc,
                categories=list(categories),
                capabilities=["openapi_spec", *[str(c).lower() for c in categories]],
                input_schema={"openapi_url": spec_url, "openapi_version": spec.get("openapiVer", "")},
                auth={"type": "varies_openapi", "card_required": False},
                pricing={"model": "varies", "unit_cost_usd": None},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "apis.guru", "privacy": "cloud"},
            )
        )
        if len(results) >= limit:
            break
    return results


def fetch_singularity_x402() -> list[ServiceCandidate]:
    """Fetch public x402 listings from api.x402layer.cc."""
    results: list[ServiceCandidate] = []
    offset = 0
    limit = 100
    while True:
        data = _fetch_json(f"{X402_LAYER_URL}?limit={limit}&offset={offset}")
        listings = data.get("listings", [])
        if not listings:
            break
        for item in listings:
            slug = item.get("slug") or item.get("id")
            ratings = []
            avg = item.get("average_rating")
            cnt = item.get("rating_count") or 0
            if avg is not None and cnt > 0:
                ratings.append({"source": "x402_marketplace", "score": float(avg), "scale_max": 5.0, "count": int(cnt)})
            price = item.get("price_per_request") if item.get("price_per_request") is not None else item.get("price")
            results.append(
                ServiceCandidate(
                    service_id=f"x402_sgl_{slug}",
                    name=item.get("name") or slug,
                    provider="x402layer",
                    protocol="x402",
                    endpoint_or_command=item.get("x402Endpoint") or item.get("payUrl") or slug,
                    description=(item.get("description") or "").strip(),
                    categories=[item.get("category") or "Other"],
                    capabilities=["x402_payment", str(item.get("type") or "endpoint")],
                    auth={"type": "x402_usdc", "card_required": False, "chain": item.get("chain")},
                    pricing={
                        "model": "per_request",
                        "unit_cost_usd": float(price) if price is not None else None,
                        "currency": item.get("currency", "USDC"),
                    },
                    trust={
                        "ratings": ratings,
                        "verified_identity": bool(item.get("seller_is_verified")),
                    },
                    attributes={
                        "source_registry": "x402layer",
                        "listing_type": item.get("type"),
                        "privacy": "cloud",
                    },
                )
            )
        if not data.get("hasMore"):
            break
        offset += limit
    return results


def fetch_bazaar_x402(max_items: int = 1200) -> list[ServiceCandidate]:
    """Fetch diverse, well-described x402 endpoints from Coinbase Bazaar discovery."""
    results: list[ServiceCandidate] = []
    seen_domains_paths: set[str] = set()
    offset = 0
    page_size = 100

    while len(results) < max_items and offset < 12000:
        try:
            data = _fetch_json(f"{BAZAAR_URL}?limit={page_size}&offset={offset}")
        except Exception:
            break
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            resource = item.get("resource") or ""
            desc = (item.get("description") or "").strip()
            if not resource or len(desc) < 20 or resource in seen_domains_paths:
                continue
            accepts = item.get("accepts") or []
            if not accepts:
                continue
            seen_domains_paths.add(resource)
            first = accepts[0]
            raw_amt = first.get("amount")
            cost_usd = None
            if raw_amt is not None and str(raw_amt).isdigit():
                cost_usd = round(int(raw_amt) / 1_000_000.0, 6)
            parsed = urllib.parse.urlparse(resource)
            bazaar_ext = (item.get("extensions") or {}).get("bazaar", {}).get("info", {})
            results.append(
                ServiceCandidate(
                    service_id=_make_id("x402_baz", resource),
                    name=f"{parsed.netloc}{parsed.path[:40]}",
                    provider=parsed.netloc,
                    protocol="x402",
                    endpoint_or_command=resource,
                    description=desc[:600],
                    categories=["x402_resource"],
                    capabilities=["x402_payment", str(item.get("type") or "http")],
                    input_schema=bazaar_ext.get("input") or {},
                    output_schema=bazaar_ext.get("output") or {},
                    auth={"type": "x402_usdc", "card_required": False, "network": first.get("network")},
                    pricing={"model": "per_request", "unit_cost_usd": cost_usd, "currency": "USDC"},
                    trust={"ratings": [], "verified_identity": False},
                    attributes={"source_registry": "coinbase_bazaar", "x402_version": item.get("x402Version"), "privacy": "cloud"},
                )
            )
            if len(results) >= max_items:
                break
        offset += page_size
    return results


def fetch_smithery_mcp(max_items: int = 1200) -> list[ServiceCandidate]:
    """Fetch popular and verified MCP servers from Smithery registry."""
    results: list[ServiceCandidate] = []
    page = 1
    page_size = 100
    while len(results) < max_items and page <= 20:
        data = _fetch_json(f"{SMITHERY_URL}?page={page}&pageSize={page_size}")
        servers = data.get("servers", [])
        if not servers:
            break
        for srv in servers:
            if srv.get("unlisted") or srv.get("inactive"):
                continue
            qname = srv.get("qualifiedName") or srv.get("id")
            desc = (srv.get("description") or "").strip()
            if len(desc) < 12:
                continue
            use_count = int(srv.get("useCount") or 0)
            score = srv.get("score")
            ratings = []
            if score is not None:
                ratings.append(
                    {
                        "source": "smithery_registry",
                        "score": round(min(5.0, float(score) * 5.0 if float(score) <= 1.0 else float(score)), 2),
                        "scale_max": 5.0,
                        "count": use_count,
                        "verified": bool(srv.get("verified")),
                    }
                )
            transport = "remote_http" if srv.get("remote") else "stdio"
            results.append(
                ServiceCandidate(
                    service_id=_make_id("mcp_sm", qname),
                    name=srv.get("displayName") or qname,
                    provider=srv.get("owner") or srv.get("namespace") or "smithery",
                    protocol="mcp",
                    endpoint_or_command=srv.get("homepage") or f"https://smithery.ai/server/{qname}",
                    description=desc[:600],
                    categories=["MCP"],
                    capabilities=["mcp_tool", transport],
                    auth={"type": "oauth_or_api_key" if srv.get("remote") else "local_env", "card_required": False},
                    pricing={"model": "open_source_or_freemium", "unit_cost_usd": 0.0},
                    trust={"ratings": ratings, "verified_identity": bool(srv.get("verified"))},
                    attributes={"source_registry": "smithery", "transport": transport, "use_count": use_count, "privacy": "cloud" if srv.get("remote") else "local_or_byok"},
                )
            )
            if len(results) >= max_items:
                break
        page += 1
    return results


def fetch_hf_local_models(limit: int = 80) -> list[ServiceCandidate]:
    """Fetch top open-weight HuggingFace models across tasks for local/Hub routing choices."""
    results: list[ServiceCandidate] = []
    for task in ("automatic-speech-recognition", "feature-extraction", "text-generation", "image-text-to-text"):
        items = _fetch_json(f"{HF_MODELS_URL}?pipeline_tag={task}&sort=downloads&direction=-1&limit={max(10, limit // 4)}")
        for m in items:
            mid = m.get("id")
            if not mid or m.get("private"):
                continue
            downloads = int(m.get("downloads") or 0)
            likes = int(m.get("likes") or 0)
            results.append(
                ServiceCandidate(
                    service_id=_make_id("local_hf", mid),
                    name=mid,
                    provider=mid.split("/")[0],
                    protocol="local_model",
                    endpoint_or_command=f"https://huggingface.co/{mid}",
                    description=f"Open-weight HuggingFace {task} model ({downloads:,} downloads, {likes} likes).",
                    categories=[task],
                    capabilities=[task, "open_weights", "local_inference"],
                    auth={"type": "none_or_hf_token", "card_required": False},
                    pricing={"model": "free_open_weights", "unit_cost_usd": 0.0},
                    trust={
                        "ratings": [{"source": "huggingface_hub_popularity", "score": min(5.0, round(3.0 + (likes / 1000.0), 2)), "scale_max": 5.0, "count": likes}],
                        "verified_identity": True,
                    },
                    attributes={"source_registry": "huggingface_hub", "downloads": downloads, "privacy": "local_only"},
                )
            )
    return results


def curated_foundation_catalog() -> list[ServiceCandidate]:
    """Foundational OpenCommerce, Dev Infra SaaS, and Local CLI/Model candidates."""
    specs = [
        ("opencommerce", "OpenCommerce (Agentcard)", "agentcard", "opencommerce", "https://opencommerce.sh/",
         "Unified commerce endpoint/MCP/SDK to search 1M+ online retail stores and execute physical-goods checkout with shopper approval.",
         ["Commerce & Payments"], ["physical_shopping", "merchant_search", "checkout_approval"],
         {"type": "agentcard_vault", "card_required": True}, {"model": "merchant_price_plus_tx", "unit_cost_usd": None},
         {"privacy": "cloud", "scope": "physical_ecommerce"}),
        ("saas_supabase", "Supabase", "supabase", "rest", "https://supabase.com/docs",
         "Managed Postgres + Auth + Storage + Realtime + Edge Functions platform with pgvector support.",
         ["Databases & Backend"], ["postgres", "auth", "vector_db", "realtime", "storage"],
         {"type": "api_key_and_oauth", "card_required": False}, {"model": "freemium_tiered", "unit_cost_usd": 0.0, "billing_cliff": "$25/mo Pro"},
         {"privacy": "cloud", "free_tier_pauses_after_inactivity": True}),
        ("saas_firebase", "Firebase", "google", "rest", "https://firebase.google.com/docs",
         "Google NoSQL Firestore + Auth + Hosting + Cloud Functions mobile/web backend.",
         ["Databases & Backend"], ["nosql", "auth", "mobile_sync", "hosting"],
         {"type": "oauth_service_account", "card_required": True, "blaze_card_required_for_functions": True},
         {"model": "freemium_payg", "unit_cost_usd": 0.0},
         {"privacy": "cloud"}),
        ("saas_neon", "Neon Postgres", "neon", "rest", "https://neon.tech/docs",
         "Serverless branched Postgres with scale-to-zero and connection pooling for serverless workloads.",
         ["Databases & Backend"], ["postgres", "branching", "serverless_db"],
         {"type": "api_key", "card_required": False}, {"model": "freemium_tiered", "unit_cost_usd": 0.0},
         {"privacy": "cloud"}),
        ("saas_firecrawl", "Firecrawl", "firecrawl", "rest", "https://docs.firecrawl.dev",
         "Web scraping, crawling, search, and JS-rendered markdown extraction API + MCP.",
         ["Search & Web"], ["scrape", "crawl", "search", "js_rendering"],
         {"type": "api_key", "card_required": False}, {"model": "credit_per_page", "unit_cost_usd": 0.002},
         {"privacy": "cloud"}),
        ("saas_tavily", "Tavily Search API", "tavily", "rest", "https://docs.tavily.com",
         "Agent-focused web search and quick answer extraction API.",
         ["Search & Web"], ["search", "rag_snippets"],
         {"type": "api_key", "card_required": False}, {"model": "credit_per_search", "unit_cost_usd": 0.008},
         {"privacy": "cloud"}),
        ("saas_modal", "Modal", "modal", "sdk_cloud", "https://modal.com/docs",
         "Serverless GPU containers (H100/B200) and sandboxes via Python SDK.",
         ["Compute & Infrastructure"], ["serverless_gpu", "sandboxes"],
         {"type": "token_and_card_required", "card_required": True, "regions_friction": ["india_rbi_emandate_stripe"]},
         {"model": "per_second_gpu", "unit_cost_usd": 3.95},
         {"privacy": "cloud"}),
        ("saas_hf_jobs", "HuggingFace Jobs", "huggingface", "rest", "https://huggingface.co/docs/hub/jobs-quickstart",
         "On-demand GPU jobs (H200/RTX 6000 PRO) and Spaces integrated with Hub datasets/models.",
         ["Compute & Infrastructure"], ["gpu_jobs", "model_hosting", "spaces"],
         {"type": "hf_token", "card_required": False}, {"model": "per_minute_credits", "unit_cost_usd": 2.75},
         {"privacy": "cloud"}),
        ("cli_yt_dlp", "yt-dlp", "oss", "cli", "yt-dlp --dump-json",
         "Local open-source CLI for downloading media and extracting video/audio metadata at zero API cost.",
         ["Media & Utilities"], ["video_download", "metadata_extract"],
         {"type": "none", "card_required": False}, {"model": "free", "unit_cost_usd": 0.0},
         {"privacy": "local_only"}),
        ("cli_ffmpeg", "ffmpeg", "oss", "cli", "ffmpeg",
         "Local open-source CLI for audio/video transcoding, slicing, and frame extraction.",
         ["Media & Utilities"], ["audio_convert", "video_transcode", "frame_extract"],
         {"type": "none", "card_required": False}, {"model": "free", "unit_cost_usd": 0.0},
         {"privacy": "local_only"}),
        ("cli_playwright", "Playwright CLI", "microsoft", "cli", "npx playwright",
         "Local headless browser automation for scraping JS-rendered sites and running UI flows offline/locally.",
         ["Search & Web"], ["browser_automation", "js_rendering", "screenshot"],
         {"type": "none", "card_required": False}, {"model": "free", "unit_cost_usd": 0.0},
         {"privacy": "local_only"}),
        ("local_whisper", "whisper.cpp", "ggml-org", "local_model", "whisper-cli",
         "Local offline speech-to-text transcription running on CPU/Apple Silicon with zero external data transfer.",
         ["AI & Machine Learning"], ["speech_to_text", "transcription"],
         {"type": "none", "card_required": False}, {"model": "free", "unit_cost_usd": 0.0},
         {"privacy": "local_only"}),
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


def build_catalog(output_path: Path, bazaar_limit: int = 1200, mcp_limit: int = 1200, apis_guru_limit: int = 1200) -> dict[str, int]:
    """Fetch all enabled registries, deduplicate by service_id, and write JSONL."""
    all_services: list[ServiceCandidate] = []
    counts: dict[str, int] = {}

    sources = [
        ("curated_foundation", curated_foundation_catalog),
        ("singularity_x402", fetch_singularity_x402),
        ("coinbase_bazaar_x402", lambda: fetch_bazaar_x402(max_items=bazaar_limit)),
        ("smithery_mcp", lambda: fetch_smithery_mcp(max_items=mcp_limit)),
        ("public_apis", lambda: parse_public_apis_markdown(_fetch_text(PUBLIC_APIS_URL))),
        ("official_mcp", lambda: parse_awesome_mcp_markdown(_fetch_text(OFFICIAL_MCP_URL), limit=200)),
        ("awesome_mcp", lambda: parse_awesome_mcp_markdown(_fetch_text(AWESOME_MCP_URL), limit=mcp_limit)),
        ("apis_guru", lambda: parse_apis_guru_catalog(_fetch_json(APIS_GURU_URL), limit=apis_guru_limit)),
        ("huggingface_local_models", lambda: fetch_hf_local_models(limit=80)),
    ]

    seen_ids: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for source_name, loader in sources:
            try:
                batch = loader()
            except Exception as exc:
                print(f"[warn] {source_name} failed: {exc}")
                counts[source_name] = 0
                continue
            added = 0
            for cand in batch:
                if cand.service_id in seen_ids:
                    continue
                seen_ids.add(cand.service_id)
                fh.write(json.dumps(cand.to_dict(), ensure_ascii=False) + "\n")
                added += 1
            counts[source_name] = added
            all_services.extend(batch[:added])

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MARC multi-protocol service catalog.")
    parser.add_argument("--out", default="data/catalog/raw_catalog.jsonl")
    parser.add_argument("--bazaar-limit", type=int, default=1200)
    parser.add_argument("--mcp-limit", type=int, default=1200)
    parser.add_argument("--apis-guru-limit", type=int, default=1200)
    args = parser.parse_args()

    counts = build_catalog(
        Path(args.out),
        bazaar_limit=args.bazaar_limit,
        mcp_limit=args.mcp_limit,
        apis_guru_limit=args.apis_guru_limit,
    )
    print(json.dumps({"counts": counts, "total": sum(counts.values())}, indent=2))


if __name__ == "__main__":
    main()
