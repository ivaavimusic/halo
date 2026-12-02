"""Multi-protocol service catalog builder for MARC.

Collects and normalizes service candidates across x402 marketplaces, MCP directories,
OpenAPI / public REST directories, OpenCommerce, developer SaaS stacks, and local
CLIs into the protocol-agnostic ``ServiceCandidate`` schema.
"""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from marc.schema import ServiceCandidate

OBSERVED_AT = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

USER_AGENT = "Mozilla/5.0 (compatible; MARC-CatalogBuilder/1.0)"
BAZAAR_URL = "https://api.cdp.coinbase.com/platform/v2/x402/discovery/resources"
X402_LAYER_URL = "https://api.x402layer.cc/api/marketplace"
SMITHERY_URL = "https://registry.smithery.ai/servers"
NPM_MCP_URL = "https://registry.npmjs.org/-/v1/search?text=keywords:mcp&size=250"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
HF_MODELS_URL = "https://huggingface.co/api/models"
APIS_GURU_URL = "https://api.apis.guru/v2/list.json"
PUBLIC_APIS_URL = "https://raw.githubusercontent.com/public-apis/public-apis/master/README.md"
GRAPHQL_APIS_URL = "https://raw.githubusercontent.com/APIs-guru/graphql-apis/master/README.md"
OFFICIAL_MCP_URL = "https://raw.githubusercontent.com/modelcontextprotocol/servers/main/README.md"
AWESOME_MCP_URL = "https://raw.githubusercontent.com/punkpeye/awesome-mcp-servers/main/README.md"
AWESOME_CLI_URL = "https://raw.githubusercontent.com/agarrharr/awesome-cli-apps/master/readme.md"
AWESOME_AGENTS_URL = "https://raw.githubusercontent.com/e2b-dev/awesome-ai-agents/main/README.md"
ZAPIER_APPS_URL = "https://zapier.com/api/v4/apps"
AWS_OFFERS_URL = "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json"
GCP_DISCOVERY_URL = "https://www.googleapis.com/discovery/v1/apis"
AZURE_PRICES_URL = "https://prices.azure.com/api/retail/prices"
CLOUDFLARE_OPENAPI_URL = "https://raw.githubusercontent.com/cloudflare/api-schemas/main/openapi.json"
N8N_NODES_URL = "https://api.github.com/repos/n8n-io/n8n/contents/packages/nodes-base/nodes"
PIPEDREAM_COMPONENTS_URL = "https://api.github.com/repos/PipedreamHQ/pipedream/contents/components"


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


def parse_graphql_apis_markdown(markdown: str) -> list[ServiceCandidate]:
    """Parse public GraphQL APIs from APIs-guru/graphql-apis README."""
    results: list[ServiceCandidate] = []
    seen: set[str] = set()
    for line in markdown.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 3 or parts[0].lower() in ("name", "---"):
            continue
        urls = re.findall(r"\((https?://[^)\s]+)\)", "|".join(parts[2:]))
        if not urls:
            continue
        url = urls[0]
        if url in seen:
            continue
        seen.add(url)
        name = _clean_md_cell(parts[0])
        desc = _clean_md_cell(parts[1])
        if len(desc) < 10:
            continue
        domain = urllib.parse.urlparse(url).netloc or name.lower()
        results.append(
            ServiceCandidate(
                service_id=_make_id("gql", url),
                name=name,
                provider=domain,
                protocol="graphql",
                endpoint_or_command=url,
                description=desc,
                categories=["GraphQL API"],
                capabilities=["graphql", "query_api"],
                auth={"type": "varies", "card_required": False},
                pricing={"model": "free_or_freemium", "unit_cost_usd": 0.0},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "apis-guru-graphql", "privacy": "cloud"},
            )
        )
    return results


def parse_awesome_cli_markdown(markdown: str, limit: int = 500) -> list[ServiceCandidate]:
    """Parse local OSS CLI apps from agarrharr/awesome-cli-apps."""
    results: list[ServiceCandidate] = []
    category = "CLI"
    seen: set[str] = set()
    for line in markdown.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            heading = re.sub(r"<[^>]+>", "", line.lstrip("# ")).strip()
            if heading and "Contents" not in heading:
                category = heading
            continue
        match = re.match(r"^\s*[-*]\s+\[([^\]]+)\]\((https?://[^)\s]+)\)\s*[-–—:]\s*(.+)$", line)
        if not match:
            continue
        name, url, desc = match.group(1).strip(), match.group(2).strip(), _clean_md_cell(match.group(3))
        if url in seen or url.startswith("#") or len(desc) < 10:
            continue
        seen.add(url)
        results.append(
            ServiceCandidate(
                service_id=_make_id("cli_dir", url),
                name=name,
                provider="oss",
                protocol="cli",
                endpoint_or_command=url,
                description=desc[:400],
                categories=[category],
                capabilities=["local_cli", category.lower()],
                auth={"type": "none", "card_required": False},
                pricing={"model": "free", "unit_cost_usd": 0.0},
                trust={"ratings": [], "verified_identity": False},
                attributes={"source_registry": "awesome-cli-apps", "privacy": "local_only"},
            )
        )
        if len(results) >= limit:
            break
    return results


def parse_awesome_ai_agents_markdown(markdown: str, limit: int = 400) -> list[ServiceCandidate]:
    """Parse agent tools and platforms from e2b-dev/awesome-ai-agents (## [Name](url) + tagline)."""
    results: list[ServiceCandidate] = []
    seen: set[str] = set()
    lines = markdown.splitlines()
    for i, line in enumerate(lines):
        match = re.match(r"^##\s+\[([^\]]+)\]\((https?://[^)\s]+)\)\s*$", line.strip())
        if not match:
            continue
        name, url = match.group(1).strip(), match.group(2).strip()
        if url in seen:
            continue
        desc = ""
        for j in range(i + 1, min(i + 5, len(lines))):
            nxt = lines[j].strip()
            if nxt and not nxt.startswith(("<", "#", "!", "-", "*")):
                desc = _clean_md_cell(nxt)
                break
        if len(desc) < 10:
            continue
        seen.add(url)
        domain = urllib.parse.urlparse(url).netloc or name.lower()
        results.append(
            ServiceCandidate(
                service_id=_make_id("agent_dir", url),
                name=name,
                provider=domain,
                protocol="agent_sdk",
                endpoint_or_command=url,
                description=desc[:400],
                categories=["AI Agents"],
                capabilities=["agent_framework"],
                auth={"type": "varies", "card_required": False},
                pricing={"model": "open_source_or_freemium", "unit_cost_usd": 0.0},
                trust={"ratings": [], "verified_identity": False},
                attributes={"source_registry": "awesome-ai-agents", "privacy": "varies"},
            )
        )
        if len(results) >= limit:
            break
    return results


def fetch_npm_mcp_packages(limit: int = 250) -> list[ServiceCandidate]:
    """Fetch MCP packages from npm registry with download and quality scores."""
    data = _fetch_json(NPM_MCP_URL)
    results: list[ServiceCandidate] = []
    for obj in data.get("objects", [])[:limit]:
        pkg = obj.get("package", {})
        name = pkg.get("name")
        desc = (pkg.get("description") or "").strip()
        if not name or len(desc) < 12:
            continue
        monthly = int((obj.get("downloads") or {}).get("monthly") or 0)
        detail = (obj.get("score") or {}).get("detail") or {}
        quality = float(detail.get("quality") or 0.5)
        ratings = [
            {
                "source": "npm_registry",
                "score": round(min(5.0, quality * 5.0), 2),
                "scale_max": 5.0,
                "count": monthly,
                "verified": True,
            }
        ]
        results.append(
            ServiceCandidate(
                service_id=_make_id("mcp_npm", name),
                name=name,
                provider=pkg.get("publisher", {}).get("username") or "npm",
                protocol="mcp",
                endpoint_or_command=f"npx -y {name}",
                description=desc[:400],
                categories=["MCP"],
                capabilities=["mcp_tool", "npm_package"],
                auth={"type": "local_env", "card_required": False},
                pricing={"model": "open_source", "unit_cost_usd": 0.0},
                trust={"ratings": ratings, "verified_identity": monthly >= 1000},
                attributes={"source_registry": "npm", "monthly_downloads": monthly, "privacy": "local_or_byok"},
            )
        )
    return results


def fetch_openrouter_models(limit: int = 250) -> list[ServiceCandidate]:
    """Fetch LLM API endpoints and per-token pricing from OpenRouter public models list."""
    data = _fetch_json(OPENROUTER_MODELS_URL)
    results: list[ServiceCandidate] = []
    for m in data.get("data", [])[:limit]:
        mid = m.get("id")
        if not mid:
            continue
        pricing = m.get("pricing") or {}
        try:
            per_1k_prompt = float(pricing.get("prompt") or 0.0) * 1000.0
            per_1k_comp = float(pricing.get("completion") or 0.0) * 1000.0
            est_call = round(per_1k_prompt * 0.5 + per_1k_comp * 0.25, 6)
        except (TypeError, ValueError):
            est_call = None
        results.append(
            ServiceCandidate(
                service_id=_make_id("llm_or", mid),
                name=m.get("name") or mid,
                provider=mid.split("/")[0],
                protocol="llm_api",
                endpoint_or_command=f"https://openrouter.ai/api/v1#{mid}",
                description=(m.get("description") or f"OpenRouter hosted model {mid}")[:400],
                categories=["AI & Machine Learning"],
                capabilities=["llm_inference", "chat_completions"],
                auth={"type": "api_key", "card_required": False},
                pricing={"model": "per_token", "unit_cost_usd": est_call, "prompt_per_token": pricing.get("prompt"), "completion_per_token": pricing.get("completion")},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "openrouter_models", "context_length": m.get("context_length"), "privacy": "cloud"},
            )
        )
    return results


def fetch_zapier_apps(max_items: int = 1200) -> list[ServiceCandidate]:
    """Fetch public SaaS apps and integration popularity/freshness from Zapier v4 directory."""
    results: list[ServiceCandidate] = []
    offset = 0
    limit = 100
    while len(results) < max_items and offset < 5000:
        data = _fetch_json(f"{ZAPIER_APPS_URL}?limit={limit}&offset={offset}")
        items = data.get("results", [])
        if not items:
            break
        for app in items:
            slug = app.get("slug") or app.get("canonical_id")
            desc = (app.get("description") or "").strip()
            if not slug or len(desc) < 12:
                continue
            cats = [c.get("title") for c in (app.get("categories") or []) if c.get("title")] or ["SaaS Integration"]
            pop = float(app.get("popularity") or 0.0)
            usage = int(app.get("zap_usage_count") or 0)
            days_upd = app.get("days_since_last_update")
            ratings = [
                {
                    "source": "zapier_directory",
                    "score": round(min(5.0, max(2.5, 2.5 + pop * 2.5 if pop <= 1.0 else min(5.0, pop / 20.0))), 2),
                    "scale_max": 5.0,
                    "count": usage,
                    "verified": not bool(app.get("is_beta")),
                    "freshness_days": int(days_upd) if isinstance(days_upd, int) else None,
                }
            ]
            results.append(
                ServiceCandidate(
                    service_id=_make_id("zapier", slug),
                    name=app.get("name") or slug,
                    provider=slug,
                    protocol="saas_connector",
                    endpoint_or_command=app.get("api_docs_url") or app.get("external_url") or app.get("app_profile_url") or "",
                    description=desc[:500],
                    categories=cats[:4],
                    capabilities=["saas_app", "workflow_integration", *[c.lower() for c in cats[:3]]],
                    auth={"type": "oauth_or_api_key", "card_required": bool(app.get("is_premium"))},
                    pricing={"model": "premium_tier" if app.get("is_premium") else "freemium_or_standard", "unit_cost_usd": None},
                    trust={"ratings": ratings, "verified_identity": bool(app.get("is_public"))},
                    attributes={
                        "source_registry": "zapier",
                        "is_premium": bool(app.get("is_premium")),
                        "zap_usage_count": usage,
                        "privacy": "cloud",
                    },
                )
            )
            if len(results) >= max_items:
                break
        if not data.get("next"):
            break
        offset += limit
    return results


def fetch_aws_services() -> list[ServiceCandidate]:
    """Fetch official AWS cloud services from AWS Pricing Offers index."""
    data = _fetch_json(AWS_OFFERS_URL)
    offers = data.get("offers", {})
    results: list[ServiceCandidate] = []
    for offer_code, meta in offers.items():
        results.append(
            ServiceCandidate(
                service_id=_make_id("aws", offer_code),
                name=offer_code,
                provider="aws",
                protocol="cloud_aws",
                endpoint_or_command=f"https://aws.amazon.com/{offer_code.lower()}/",
                description=f"Official AWS cloud service '{offer_code}' (pricing offer {meta.get('offerCode', offer_code)}).",
                categories=["Cloud Infrastructure", "AWS"],
                capabilities=["aws_cloud", offer_code.lower()],
                auth={"type": "iam_sigv4", "card_required": True},
                pricing={"model": "pay_as_you_go", "unit_cost_usd": None},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "aws_pricing_index", "privacy": "cloud"},
            )
        )
    return results


def _fetch_github_dir_names(api_url: str, prefix: str, protocol: str, source_registry: str, repo_base: str, limit: int) -> list[ServiceCandidate]:
    items = _fetch_json(api_url)
    results: list[ServiceCandidate] = []
    for entry in items:
        if entry.get("type") != "dir":
            continue
        name = entry.get("name", "")
        if not name or name.startswith("."):
            continue
        results.append(
            ServiceCandidate(
                service_id=_make_id(prefix, name),
                name=name,
                provider=name.lower(),
                protocol=protocol,
                endpoint_or_command=f"{repo_base}/{name}",
                description=f"{source_registry} open-source integration component for {name}.",
                categories=["Automation & Integrations"],
                capabilities=["workflow_connector", name.lower()],
                auth={"type": "oauth_or_api_key", "card_required": False},
                pricing={"model": "open_source_or_byok", "unit_cost_usd": 0.0},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": source_registry, "privacy": "self_hosted_or_cloud"},
            )
        )
        if len(results) >= limit:
            break
    return results


def _normalize_candidate_signals(cand: ServiceCandidate) -> ServiceCandidate:
    """Separate popularity, adoption, reputation, reliability, and developer friction signals."""
    trust = dict(cand.trust or {})
    ratings = list(trust.get("ratings") or [])

    popularity: list[dict[str, Any]] = list(trust.get("popularity_signals") or [])
    adoption: list[dict[str, Any]] = list(trust.get("adoption_signals") or [])
    reputation: list[dict[str, Any]] = list(trust.get("reputation_signals") or [])
    reliability: list[dict[str, Any]] = list(trust.get("reliability_signals") or [])
    friction: list[dict[str, Any]] = list(trust.get("developer_friction_signals") or [])

    for r in ratings:
        src = str(r.get("source") or "unknown")
        ts = r.get("observed_at") or OBSERVED_AT
        if src in ("huggingface_hub_popularity", "npm_registry", "zapier_directory", "smithery_registry"):
            popularity.append(
                {
                    "source": src,
                    "score": r.get("score"),
                    "scale_max": r.get("scale_max", 5.0),
                    "usage_count": r.get("count", 0),
                    "freshness_days": r.get("freshness_days"),
                    "observed_at": ts,
                }
            )
            if r.get("verified") or (r.get("count") or 0) >= 100:
                adoption.append({"source": src, "verified": bool(r.get("verified")), "count": r.get("count", 0), "observed_at": ts})
        elif src == "stackoverflow_support":
            friction.append({"source": src, "score": r.get("score"), "scale_max": r.get("scale_max", 5.0), "issue_count": r.get("count", 0), "observed_at": ts})
        else:
            reputation.append(
                {
                    "source": src,
                    "score": r.get("score"),
                    "scale_max": r.get("scale_max", 5.0),
                    "review_count": r.get("count", 0),
                    "verified": bool(r.get("verified")),
                    "freshness_days": r.get("freshness_days"),
                    "observed_at": ts,
                }
            )

    if trust.get("historical_success_rate") is not None and not reliability:
        reliability.append(
            {
                "source": cand.attributes.get("source_registry", "catalog"),
                "historical_success_rate": trust.get("historical_success_rate"),
                "latency_ms": trust.get("latency_ms"),
                "observed_at": OBSERVED_AT,
            }
        )

    trust["popularity_signals"] = popularity
    trust["adoption_signals"] = adoption
    trust["reputation_signals"] = reputation
    trust["reliability_signals"] = reliability
    trust["developer_friction_signals"] = friction
    trust.setdefault("review_status", "present" if reputation else "missing_not_negative")
    cand.trust = trust
    cand.attributes.setdefault("observed_at", OBSERVED_AT)
    if "unit" not in cand.pricing:
        cand.pricing["unit"] = "USD_per_call" if cand.pricing.get("unit_cost_usd") is not None else "unspecified"
    return cand


def fetch_gcp_apis(limit: int = 550) -> list[ServiceCandidate]:
    """Fetch official Google Cloud / Google APIs from Google Discovery index."""
    data = _fetch_json(GCP_DISCOVERY_URL)
    results: list[ServiceCandidate] = []
    for item in data.get("items", [])[:limit]:
        name = item.get("name")
        if not name:
            continue
        desc = (item.get("description") or item.get("title") or "").strip()
        results.append(
            ServiceCandidate(
                service_id=_make_id("gcp", f"{name}:{item.get('version', '')}"),
                name=item.get("title") or name,
                provider="google_cloud",
                protocol="cloud_gcp",
                endpoint_or_command=item.get("documentationLink") or item.get("discoveryRestUrl") or "",
                description=desc[:450],
                categories=["Cloud Infrastructure", "Google Cloud"],
                capabilities=["gcp_cloud", name.lower()],
                input_schema={"discovery_url": item.get("discoveryRestUrl", ""), "version": item.get("version", "")},
                auth={"type": "oauth2_or_iam", "card_required": True},
                pricing={"model": "pay_as_you_go_or_quota", "unit_cost_usd": None, "unit": "varies_by_api"},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "gcp_discovery", "preferred": bool(item.get("preferred")), "privacy": "cloud"},
            )
        )
    return results


def fetch_azure_services(limit: int = 250) -> list[ServiceCandidate]:
    """Fetch unique Microsoft Azure services & unit pricing from Azure Retail Prices API."""
    seen_services: dict[str, dict[str, Any]] = {}
    url = AZURE_PRICES_URL
    for _ in range(3):
        data = _fetch_json(url)
        for row in data.get("Items", []):
            sname = row.get("serviceName")
            if not sname or sname in seen_services:
                continue
            seen_services[sname] = row
            if len(seen_services) >= limit:
                break
        next_link = data.get("NextPageLink")
        if not next_link or "$top=-" in next_link or len(seen_services) >= limit:
            break
        url = next_link

    results: list[ServiceCandidate] = []
    for sname, row in seen_services.items():
        fam = row.get("serviceFamily") or "Cloud"
        unit = row.get("unitOfMeasure") or "unit"
        price = row.get("retailPrice")
        results.append(
            ServiceCandidate(
                service_id=_make_id("azure", sname),
                name=sname,
                provider="microsoft_azure",
                protocol="cloud_azure",
                endpoint_or_command=f"https://azure.microsoft.com/en-us/products/",
                description=f"Microsoft Azure {fam} service: {row.get('productName') or sname} ({row.get('meterName') or 'metered'}).",
                categories=["Cloud Infrastructure", "Azure", fam],
                capabilities=["azure_cloud", fam.lower(), sname.lower()],
                auth={"type": "entra_id_rbac", "card_required": True},
                pricing={
                    "model": row.get("type") or "Consumption",
                    "unit_cost_usd": float(price) if isinstance(price, (int, float)) else None,
                    "currency": row.get("currencyCode", "USD"),
                    "unit": unit,
                },
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "azure_retail_prices", "privacy": "cloud"},
            )
        )
    return results


def fetch_cloudflare_services(max_groups: int = 80) -> list[ServiceCandidate]:
    """Group Cloudflare OpenAPI into products while preserving endpoint-level operations & parameter schemas."""
    spec = _fetch_json(CLOUDFLARE_OPENAPI_URL, timeout=45)
    paths = spec.get("paths", {})
    groups: dict[str, list[dict[str, Any]]] = {}

    for path, methods in paths.items():
        segs = [s for s in path.strip("/").split("/") if not s.startswith("{")]
        # Group by resource domain after accounts/{id} or zones/{id}
        if len(segs) >= 2 and segs[0] in ("accounts", "zones", "user", "organizations"):
            group = segs[1]
        elif segs:
            group = segs[0]
        else:
            group = "core"
        if not isinstance(methods, dict):
            continue
        for method, op in methods.items():
            if method.lower() not in ("get", "post", "put", "patch", "delete") or not isinstance(op, dict):
                continue
            params = [p.get("name") for p in (op.get("parameters") or []) if isinstance(p, dict) and p.get("name")]
            groups.setdefault(group, []).append(
                {
                    "method": method.upper(),
                    "path": path,
                    "summary": (op.get("summary") or op.get("operationId") or "")[:120],
                    "params": params[:6],
                }
            )

    sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_groups]
    results: list[ServiceCandidate] = []
    for group, ops in sorted_groups:
        caps = sorted({op["summary"].split()[0].lower() for op in ops if op["summary"]})[:6]
        results.append(
            ServiceCandidate(
                service_id=_make_id("cf", group),
                name=f"Cloudflare {group.replace('-', ' ').replace('_', ' ').title()}",
                provider="cloudflare",
                protocol="rest",
                endpoint_or_command=f"https://api.cloudflare.com/client/v4 ({len(ops)} endpoints)",
                description=f"Cloudflare '{group}' API group covering {len(ops)} endpoints (e.g., {', '.join(o['summary'] for o in ops[:3] if o['summary'])}).",
                categories=["Cloud Infrastructure", "Cloudflare"],
                capabilities=["cloudflare_api", group.lower(), *caps],
                input_schema={"endpoint_count": len(ops), "sample_operations": ops[:8]},
                auth={"type": "bearer_api_token", "card_required": False},
                pricing={"model": "freemium_or_usage", "unit_cost_usd": 0.0, "unit": "tier_based"},
                trust={"ratings": [], "verified_identity": True},
                attributes={"source_registry": "cloudflare_openapi", "privacy": "cloud"},
            )
        )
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
         {"model": "per_second_gpu", "unit_cost_usd": 3.95, "unit": "USD_per_H100_hour"},
         {"privacy": "cloud"}),
        ("saas_hf_jobs", "HuggingFace Jobs", "huggingface", "rest", "https://huggingface.co/docs/hub/jobs-quickstart",
         "On-demand GPU jobs (H200/RTX 6000 PRO) and Spaces integrated with Hub datasets/models.",
         ["Compute & Infrastructure"], ["gpu_jobs", "model_hosting", "spaces"],
         {"type": "hf_token", "card_required": False}, {"model": "per_minute_credits", "unit_cost_usd": 2.75, "unit": "USD_per_RTX6000_hour"},
         {"privacy": "cloud"}),
        ("saas_runpod", "RunPod", "runpod", "rest", "https://docs.runpod.io",
         "On-demand GPU pods and serverless GPU endpoints billed per second across consumer and datacenter GPUs.",
         ["Compute & Infrastructure"], ["gpu_pods", "serverless_gpu"],
         {"type": "api_key", "card_required": True}, {"model": "per_hour_gpu", "unit_cost_usd": 1.99, "unit": "USD_per_GPU_hour"},
         {"privacy": "cloud"}),
        ("saas_vast_ai", "Vast.ai", "vast.ai", "rest", "https://docs.vast.ai/api-reference",
         "Decentralized spot/on-demand GPU marketplace offering low-cost H100/RTX 4090 hosts with varying host reliability.",
         ["Compute & Infrastructure"], ["gpu_marketplace", "spot_gpu"],
         {"type": "api_key", "card_required": True}, {"model": "marketplace_auction", "unit_cost_usd": 0.45, "unit": "USD_per_GPU_hour"},
         {"privacy": "cloud", "host_variance": "high"}),
        ("saas_lambda_cloud", "Lambda Cloud", "lambda", "rest", "https://docs.lambdalabs.com/api/cloud",
         "Dedicated bare-metal and cloud NVIDIA H100/B200 GPU instances and clusters for AI training.",
         ["Compute & Infrastructure"], ["gpu_instances", "bare_metal_gpu"],
         {"type": "api_key", "card_required": True}, {"model": "per_hour_gpu", "unit_cost_usd": 2.49, "unit": "USD_per_H100_hour"},
         {"privacy": "cloud"}),
        ("saas_digitalocean", "DigitalOcean", "digitalocean", "rest", "https://docs.digitalocean.com/reference/api/",
         "Developer-friendly cloud VMs (Droplets), managed Postgres, App Platform, and Spaces object storage.",
         ["Cloud Infrastructure"], ["vps", "managed_db", "object_storage"],
         {"type": "oauth_or_token", "card_required": True}, {"model": "monthly_or_hourly", "unit_cost_usd": 4.0, "unit": "USD_per_month_base"},
         {"privacy": "cloud"}),
        ("saas_hetzner", "Hetzner Cloud", "hetzner", "rest", "https://docs.hetzner.cloud/",
         "High price-performance European/US bare-metal and cloud VPS servers with generous included bandwidth.",
         ["Cloud Infrastructure"], ["vps", "bare_metal", "low_egress_cost"],
         {"type": "api_token", "card_required": True, "strict_kyc_on_signup": True}, {"model": "hourly_capped_monthly", "unit_cost_usd": 3.79, "unit": "EUR_per_month_base"},
         {"privacy": "cloud"}),
        ("saas_railway", "Railway", "railway", "graphql", "https://docs.railway.app/reference/public-api",
         "Usage-based PaaS for deploying containers, workers, cron jobs, and databases from GitHub.",
         ["Compute & Infrastructure"], ["paas", "containers", "managed_db"],
         {"type": "api_token", "card_required": False}, {"model": "usage_per_vcpu_ram", "unit_cost_usd": 5.0, "unit": "USD_per_month_trial_then_usage"},
         {"privacy": "cloud"}),
        ("saas_render", "Render", "render", "rest", "https://api-docs.render.com/",
         "Managed PaaS for web services, background workers, cron jobs, and Postgres with predictable tiers.",
         ["Compute & Infrastructure"], ["paas", "web_services", "cron"],
         {"type": "api_key", "card_required": False}, {"model": "freemium_tiered", "unit_cost_usd": 0.0, "unit": "USD_per_month_free_spins_down"},
         {"privacy": "cloud"}),
        ("saas_singularity_compute", "Singularity Compute", "singularity_compute", "x402", "https://compute.x402layer.cc/compute/plans",
         "Pay-per-provision cloud VPS & Agent Pods over Vultr/DigitalOcean supporting x402 USDC and MPP payments without human card setup.",
         ["Compute & Infrastructure"], ["vps", "agent_pods", "x402_payment", "mpp_payment"],
         {"type": "wallet_signature_or_api_key", "card_required": False}, {"model": "prepaid_hourly_markup", "unit_cost_usd": None, "unit": "USD_per_hour"},
         {"privacy": "cloud", "supports_protocols": ["x402", "mpp"]}),
        ("sec_doppler", "Doppler", "doppler", "rest", "https://docs.doppler.com/reference/api",
         "Centralized secrets and environment-variable sync platform across local dev, CI, and cloud hosts.",
         ["Security & Identity"], ["secrets_management", "env_sync"],
         {"type": "service_token", "card_required": False}, {"model": "freemium_per_seat", "unit_cost_usd": 0.0, "unit": "USD_per_user_month"},
         {"privacy": "cloud"}),
        ("comm_twilio", "Twilio", "twilio", "rest", "https://www.twilio.com/docs/usage/api",
         "Global programmable SMS, voice, WhatsApp, and phone verification REST API.",
         ["Communication"], ["sms", "voice", "2fa_verify"],
         {"type": "basic_auth_sid_token", "card_required": True, "a2p_10dlc_registration_required": True},
         {"model": "pay_per_message", "unit_cost_usd": 0.0079, "unit": "USD_per_SMS"},
         {"privacy": "cloud"}),
        ("defi_uniswap", "Uniswap API & Subgraphs", "uniswap", "rest", "https://docs.uniswap.org/",
         "Decentralized AMM swap routing, liquidity pool quotes, and on-chain EVM token pricing across Ethereum, Base, and Arbitrum.",
         ["Finance & Crypto", "DeFi"], ["dex_swap", "token_quotes", "evm_liquidity"],
         {"type": "none_or_api_key", "card_required": False}, {"model": "free_plus_gas", "unit_cost_usd": 0.0, "unit": "gas_and_protocol_fee"},
         {"privacy": "onchain_public"}),
        ("defi_hyperliquid", "Hyperliquid Info & Exchange API", "hyperliquid", "rest", "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api",
         "High-throughput L1 perpetual futures orderbook, market data, funding rates, and signed trade execution API.",
         ["Finance & Crypto", "DeFi"], ["perps_orderbook", "market_data", "trade_execution"],
         {"type": "eip712_wallet_signature", "card_required": False}, {"model": "maker_taker_bps", "unit_cost_usd": 0.0, "unit": "bps_per_fill"},
         {"privacy": "onchain_public"}),
        ("defi_jupiter", "Jupiter Aggregator API", "jupiter", "rest", "https://station.jup.ag/docs/apis/swap-api",
         "Solana DEX swap aggregator providing optimal route quotes, token prices, and limit orders.",
         ["Finance & Crypto", "DeFi"], ["solana_dex_routing", "swap_quotes", "token_prices"],
         {"type": "none_or_api_key", "card_required": False}, {"model": "free_or_platform_fee", "unit_cost_usd": 0.0, "unit": "bps_optional"},
         {"privacy": "onchain_public"}),
        ("defi_meteora", "Meteora DLMM & Pools API", "meteora", "rest", "https://docs.meteora.ag/",
         "Solana Dynamic Liquidity Market Maker (DLMM) pool analytics, yield vaults, and swap/LP APIs.",
         ["Finance & Crypto", "DeFi"], ["solana_dlmm", "liquidity_pools", "yield_data"],
         {"type": "none", "card_required": False}, {"model": "free_plus_solana_tx", "unit_cost_usd": 0.0, "unit": "tx_fee"},
         {"privacy": "onchain_public"}),
        ("defi_streamflow", "Streamflow Protocol API", "streamflow", "rest", "https://docs.streamflow.finance/",
         "Token vesting, payroll streaming, staking, and locked treasury distribution APIs on Solana and EVM.",
         ["Finance & Crypto", "DeFi"], ["token_vesting", "payment_streaming", "payroll"],
         {"type": "wallet_or_api_key", "card_required": False}, {"model": "protocol_fee_pct", "unit_cost_usd": 0.0, "unit": "pct_of_stream"},
         {"privacy": "onchain_public"}),
        ("defi_defillama", "DefiLlama API", "defillama", "rest", "https://defillama.com/docs/api",
         "Open multi-chain DeFi TVL, protocol yields, stablecoin flows, and historical token price REST API.",
         ["Finance & Crypto", "DeFi"], ["tvl_analytics", "yield_rates", "token_prices"],
         {"type": "none_free_tier", "card_required": False}, {"model": "freemium", "unit_cost_usd": 0.0, "unit": "USD_per_call"},
         {"privacy": "cloud"}),
        ("defi_helius", "Helius Solana RPC & DAS API", "helius", "rest", "https://docs.helius.dev/",
         "Solana enhanced RPC, webhooks, Digital Asset Standard (DAS) metadata, and transaction parsing API.",
         ["Finance & Crypto", "DeFi"], ["solana_rpc", "webhooks", "tx_parsing"],
         {"type": "api_key", "card_required": False}, {"model": "freemium_credits", "unit_cost_usd": 0.0, "unit": "credits_per_call"},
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


def build_catalog(
    output_path: Path,
    bazaar_limit: int = 600,
    mcp_limit: int = 600,
    apis_guru_limit: int = 600,
    zapier_limit: int = 600,
) -> dict[str, int]:
    """Fetch all enabled registries with balanced per-source caps, normalize trust signals, and write JSONL."""
    counts: dict[str, int] = {}

    sources = [
        ("curated_foundation", curated_foundation_catalog),
        ("singularity_x402", fetch_singularity_x402),
        ("coinbase_bazaar_x402", lambda: fetch_bazaar_x402(max_items=bazaar_limit)),
        ("smithery_mcp", lambda: fetch_smithery_mcp(max_items=mcp_limit)),
        ("npm_mcp", lambda: fetch_npm_mcp_packages(limit=250)),
        ("public_apis", lambda: parse_public_apis_markdown(_fetch_text(PUBLIC_APIS_URL))[:600]),
        ("graphql_apis", lambda: parse_graphql_apis_markdown(_fetch_text(GRAPHQL_APIS_URL))),
        ("official_mcp", lambda: parse_awesome_mcp_markdown(_fetch_text(OFFICIAL_MCP_URL), limit=200)),
        ("awesome_mcp", lambda: parse_awesome_mcp_markdown(_fetch_text(AWESOME_MCP_URL), limit=mcp_limit)),
        ("awesome_cli", lambda: parse_awesome_cli_markdown(_fetch_text(AWESOME_CLI_URL), limit=400)),
        ("awesome_ai_agents", lambda: parse_awesome_ai_agents_markdown(_fetch_text(AWESOME_AGENTS_URL), limit=350)),
        ("zapier_apps", lambda: fetch_zapier_apps(max_items=zapier_limit)),
        ("aws_services", fetch_aws_services),
        ("gcp_apis", lambda: fetch_gcp_apis(limit=550)),
        ("azure_services", lambda: fetch_azure_services(limit=250)),
        ("cloudflare_services", lambda: fetch_cloudflare_services(max_groups=80)),
        ("n8n_nodes", lambda: _fetch_github_dir_names(N8N_NODES_URL, "n8n", "workflow_node", "n8n", "https://github.com/n8n-io/n8n/tree/master/packages/nodes-base/nodes", 400)),
        ("pipedream_components", lambda: _fetch_github_dir_names(PIPEDREAM_COMPONENTS_URL, "pipedream", "workflow_connector", "pipedream", "https://github.com/PipedreamHQ/pipedream/tree/master/components", 500)),
        ("apis_guru", lambda: parse_apis_guru_catalog(_fetch_json(APIS_GURU_URL), limit=apis_guru_limit)),
        ("openrouter_models", lambda: fetch_openrouter_models(limit=250)),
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
                cand = _normalize_candidate_signals(cand)
                fh.write(json.dumps(cand.to_dict(), ensure_ascii=False) + "\n")
                added += 1
            counts[source_name] = added

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MARC multi-protocol service catalog.")
    parser.add_argument("--out", default="data/catalog/raw_catalog.jsonl")
    parser.add_argument("--bazaar-limit", type=int, default=600)
    parser.add_argument("--mcp-limit", type=int, default=600)
    parser.add_argument("--apis-guru-limit", type=int, default=600)
    parser.add_argument("--zapier-limit", type=int, default=600)
    args = parser.parse_args()

    counts = build_catalog(
        Path(args.out),
        bazaar_limit=args.bazaar_limit,
        mcp_limit=args.mcp_limit,
        apis_guru_limit=args.apis_guru_limit,
        zapier_limit=args.zapier_limit,
    )
    print(json.dumps({"counts": counts, "total": sum(counts.values())}, indent=2))


if __name__ == "__main__":
    main()
