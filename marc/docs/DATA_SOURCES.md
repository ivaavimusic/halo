# MARC Data Sources & Multi-Registry Inventory

> **Principle:** *Train the intelligence, not the marketplace.*  
> Real registries supply realistic service diversity, schemas, pricing structures, and genuine developer feedback. Dynamic service metadata is always injected at inference time, while synthetic tools, counterfactual constraint shifts, and adversarial variations prevent provider memorization.

---

## 1. Explored & Integrated Service Registries (`marc/catalog_builder.py`)

| Source | Endpoint / Origin | Protocol(s) | Status | What Is Extracted | Trust / Pricing Signals |
|---|---|---|---|---|---|
| **Coinbase x402 Bazaar** | `https://api.cdp.coinbase.com/platform/v2/x402/discovery/resources` (93,076 total resources indexed; sampled up to 1,200 deduplicated well-described endpoints) | `x402` | Active | Resource URL, HTTP method, input/output JSON schema (`extensions.bazaar.info`), description, network (`eip155:8453`, etc.) | Exact USDC micro-unit price (`amount / 1e6`), timeout, schema completeness |
| **Singularity x402 Marketplace** | `https://api.x402layer.cc/api/marketplace` (22 public listings) | `x402` | Active | Slug, name, category, description, pricing mode (`direct`), chain (`base`/`solana`/`both`), endpoint URL | `average_rating`, `rating_count`, `seller_is_verified`, USDC `price_per_request` |
| **Smithery MCP Registry** | `https://registry.smithery.ai/servers` (20,739 total servers; top ~1,200 pulled) | `mcp` | Active | `qualifiedName`, `displayName`, `description`, `remote` vs `stdio`, `homepage`, `owner` | `useCount`, `score` (normalized 0–5), `verified` flag |
| **Official MCP Servers** | `https://raw.githubusercontent.com/modelcontextprotocol/servers/main/README.md` | `mcp` | Active | Reference server names, URLs, descriptions, categories | `verified_identity: true` (official reference servers) |
| **Awesome MCP Servers** | `https://raw.githubusercontent.com/punkpeye/awesome-mcp-servers/main/README.md` (~1.78 MB README; top ~1,200 parsed) | `mcp` | Active | Category, repo/server name, transport hint (`stdio` vs `remote_http`), description | Open-source repo provenance |
| **Public APIs Directory** | `https://raw.githubusercontent.com/public-apis/public-apis/master/README.md` (2,558 unique rows parsed) | `rest` | Active | API name, URL, category, description, auth type (`none`, `apiKey`, `OAuth`), HTTPS, CORS | Free vs auth-gated metadata |
| **APIs.guru OpenAPI Directory** | `https://api.apis.guru/v2/list.json` (2,529 specs; up to 1,200 well-described APIs parsed) | `rest` | Active | Title, provider, categories (`x-apisguru-categories`), OpenAPI version, spec URL (`swaggerUrl`) | Formal OpenAPI spec availability |
| **HuggingFace Hub Top Models** | `https://huggingface.co/api/models` (`automatic-speech-recognition`, `feature-extraction`, `text-generation`, `image-text-to-text`) | `local_model` | Active | Model ID, pipeline task, public status, downloads, likes | Popularity-normalized score (`huggingface_hub_popularity`), `$0` local open-weight option |
| **OpenCommerce (`Agentcard`)** | `https://opencommerce.sh/` (`@agent-cards/commerce-sdk`) | `opencommerce` | Active (Curated) | Physical-retail search & checkout capabilities, Agentcard Vault approval flow | `card_required: true`, merchant monitoring scope |
| **Foundational SaaS & Local CLIs** | `marc/catalog_builder.py` + `marc/review_enricher.py` (28 anchor tools across DBs, Auth, Compute, Search, LLMs, Payments, Email, CLIs) | `rest`, `sdk_cloud`, `sdk_oss`, `cli`, `local_model` | Active | Core competing tools (`Supabase`, `Firebase`, `Neon`, `Turso`, `Convex`, `Upstash`, `Better Auth`, `Clerk`, `Auth0`, `Modal`, `HF Jobs`, `Cloudflare Workers`, `Vercel`, `RunPod`, `Firecrawl`, `Tavily`, `Exa`, `Nebius`, `OpenRouter`, `Stripe`, `Polar`, `Resend`, `yt-dlp`, `ffmpeg`, `Playwright`, `DuckDB`, `whisper.cpp`) | Detailed pricing cliffs, billing gates, local-only privacy tags |

### Sources Probed & Excluded (with Observed Reasons)
- **Glama MCP API (`https://glama.ai/api/mcp/v1/servers`):** Returned `HTTP 401 Unauthorized` — excluded in favor of Smithery + Official MCP + Awesome MCP.
- **PulseMCP API (`https://api.pulsemcp.com/v0beta/servers`):** Returned `HTTP 410 Gone` — deprecated endpoint.

---

## 2. Multi-Source Sentiment, Ratings & Review Enrichment (`marc/review_enricher.py`)

Every foundational competing tool is enriched across **multiple independent review & limitation channels** so MARC learns to weigh real-world drawbacks, pricing cliffs, and cross-source trust evidence rather than marketing descriptions:

1. **Product Hunt, G2, AlternativeTo, and Trustpilot (via Firecrawl `/v2/search`):**
   - Captures real user pros/cons summaries and platform sentiment scores (`producthunt_g2_reviews`).
2. **Reddit Developer Threads (`r/webdev`, `r/SaaS`, `r/Supabase`, `r/Firebase`, `r/LocalLLaMA`, etc.) + Official Pricing/Limits Docs (via Firecrawl `/v2/search`):**
   - Captures free-tier traps (e.g., project auto-pausing), billing card/RBI/Stripe restrictions, rate limits (RPM/TPM), and scaling failure modes (`dev_reviews_firecrawl`).
3. **Hacker News Discussions (via Algolia HN Search API `https://hn.algolia.com/api/v1/search`):**
   - Captures high-signal community discussions, points, and comment volume at zero Firecrawl credit cost.
4. **Structured Extraction (via Nebius Token Factory `Qwen/Qwen3-30B-A3B-Instruct-2507`):**
   - Strictly grounded in retrieved snippets only (no fabricated claims), outputting:
     - `best_for`: verified strengths
     - `known_limitations`: operational drawbacks
     - `pricing_cliffs`: sudden tier jumps / egress / MAU overages
     - `rate_limits`: RPM/TPM/concurrency limits
     - `auth_geo_gotchas`: card requirements, regional payment blocks, mandatory OAuth/verification
     - `user_reviews`: list of `{source, sentiment, summary}` across multiple reviewers/channels
     - `source_urls`: full provenance URLs

---

## 3. Synthetic Tools & Behavioral Scenario Generation (Next Step: `marc/dataset_synth.py`)

To prevent overfitting to existing providers or URLs:
- **Synthetic Service Generator:** Creates completely fictional providers, randomized IDs, randomized multi-source rating profiles (`erc8004`, `producthunt_g2_reviews`, `reddit_hn_consensus`, and unseen synthetic sources like `audit_oracle_v2`), randomized pricing/auth specs, and **synthetic/unseen protocols** (e.g., `mesh_rpc_v2`, `agent_stream_v1`).
- **Counterfactual Scenario Generator:** Holds the candidate pool constant while mutating single constraints (budget, privacy, min rating, required reputation source, allowed protocols, latency cap) to teach strict constraint adherence and abstention.
- **Adversarial Generator:** Injects prompt-injection strings inside untrusted tool descriptions/reviews, fake unverified 5.0 hype vs verified negative reviews, hidden fees, and excessive permission scopes.
- **Zero-Leakage Holdout Split:** Entire service families, categories, and protocols are held out before generating `eval_unseen.jsonl` so evaluation strictly measures behavioral generalization to unseen services and protocols.
