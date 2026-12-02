# MARC Data Sources & Multi-Registry Inventory

> **Principle:** *Train the intelligence, not the marketplace.*  
> Real registries supply realistic service diversity, schemas, pricing structures, and genuine developer feedback. Dynamic service metadata is always injected at inference time, while synthetic tools, counterfactual constraint shifts, and adversarial variations prevent provider memorization.

---

## 1. Explored & Integrated Service Registries (`marc/catalog_builder.py`)

| Source | Endpoint / Origin | Protocol(s) | Status | What Is Extracted | Trust / Pricing Signals |
|---|---|---|---|---|---|
| **Coinbase x402 Bazaar** | `https://api.cdp.coinbase.com/platform/v2/x402/discovery/resources` (93,076 total resources indexed; sampled up to 1,200 deduplicated well-described endpoints) | `x402` | Active | Resource URL, HTTP method, input/output JSON schema (`extensions.bazaar.info`), description, network (`eip155:8453`, etc.) | Exact USDC micro-unit price (`amount / 1e6`), timeout, schema completeness |
| **Singularity x402 Marketplace** | `https://api.x402layer.cc/api/marketplace` (22 public listings) | `x402` | Active | Slug, name, category, description, pricing mode (`direct`), chain (`base`/`solana`/`both`), endpoint URL | `average_rating`, `rating_count`, `seller_is_verified`, USDC `price_per_request` |
| **Smithery MCP Registry** | `https://registry.smithery.ai/servers` (20,739 total servers) | `mcp` | Active | `qualifiedName`, `displayName`, `description`, `remote` vs `stdio`, `homepage`, `owner` | `useCount`, `score` (normalized 0–5), `verified` flag |
| **npm MCP Packages** | `https://registry.npmjs.org/-/v1/search?text=keywords:mcp&size=250` | `mcp` | Active | Package name, `npx -y` command, publisher, description | Monthly download counts + npm `quality` score (`npm_registry`) |
| **Official MCP Servers** | `https://raw.githubusercontent.com/modelcontextprotocol/servers/main/README.md` | `mcp` | Active | Reference server names, URLs, descriptions, categories | `verified_identity: true` (official reference servers) |
| **Awesome MCP Servers** | `https://raw.githubusercontent.com/punkpeye/awesome-mcp-servers/main/README.md` (~1.78 MB README; top ~1,200 parsed) | `mcp` | Active | Category, repo/server name, transport hint (`stdio` vs `remote_http`), description | Open-source repo provenance |
| **Public APIs Directory** | `https://raw.githubusercontent.com/public-apis/public-apis/master/README.md` (2,558 unique rows parsed) | `rest` | Active | API name, URL, category, description, auth type (`none`, `apiKey`, `OAuth`), HTTPS, CORS | Free vs auth-gated metadata |
| **Public GraphQL APIs** | `https://raw.githubusercontent.com/APIs-guru/graphql-apis/master/README.md` | `graphql` | Active | GraphQL API name, endpoint/explorer URL, description | GraphQL protocol & query metadata |
| **APIs.guru OpenAPI Directory** | `https://api.apis.guru/v2/list.json` (2,529 specs; up to 1,200 well-described APIs parsed) | `rest` | Active | Title, provider, categories (`x-apisguru-categories`), OpenAPI version, spec URL (`swaggerUrl`) | Formal OpenAPI spec availability |
| **Zapier App Directory** | `https://zapier.com/api/v4/apps` (10,661 total SaaS integrations; top ~1,200 pulled) | `saas_connector` | Active | App slug, name, API docs URL, categories, description | `popularity`, `zap_usage_count`, `days_since_last_update`, `is_premium` (`zapier_directory`) |
| **AWS Official Services Index** | `https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json` (276 official AWS services) | `cloud_aws` | Active | Service offer code, AWS service URL | IAM SigV4 auth, card required, pay-as-you-go |
| **Google Cloud Discovery APIs** | `https://www.googleapis.com/discovery/v1/apis` (528 Google/GCP APIs) | `cloud_gcp` | Active | API name, version, title, discovery REST URL, docs link | OAuth2/IAM, preferred flag, pay-as-you-go |
| **Microsoft Azure Retail Prices** | `https://prices.azure.com/api/retail/prices` (up to 250 unique services) | `cloud_azure` | Active | Service family, service name, product/meter name | Live retail USD price + `unitOfMeasure` |
| **Cloudflare OpenAPI** | `https://raw.githubusercontent.com/cloudflare/api-schemas/main/openapi.json` (2,454 endpoints grouped into 80 product areas) | `rest` | Active | Product group + preserved endpoint-level `sample_operations` (HTTP method, path, summary, parameter names) | Tier/usage pricing, bearer token auth |
| **n8n Integration Nodes** | `https://api.github.com/repos/n8n-io/n8n/contents/packages/nodes-base/nodes` (up to 400 nodes) | `workflow_node` | Active | Self-hostable integration node name & repo path | OSS / BYOK auth (`n8n`) |
| **Pipedream Components** | `https://api.github.com/repos/PipedreamHQ/pipedream/contents/components` (up to 500 components) | `workflow_connector` | Active | App/API connector component name & repo path | OSS / BYOK auth (`pipedream`) |
| **OpenRouter Models API** | `https://openrouter.ai/api/v1/models` (250+ hosted models pulled) | `llm_api` | Active | Model ID, provider, description, `context_length` | Exact prompt & completion per-token USD pricing |
| **Awesome CLI Apps** | `https://raw.githubusercontent.com/agarrharr/awesome-cli-apps/master/readme.md` (up to 400 CLIs) | `cli` | Active | Tool name, category, repo URL, description | `$0`, `privacy: local_only` |
| **Awesome AI Agents** | `https://raw.githubusercontent.com/e2b-dev/awesome-ai-agents/main/README.md` (up to 350 tools) | `agent_sdk` | Active | Agent framework/tool name, category, URL, description | Ecosystem categorization |
| **HuggingFace Hub Top Models** | `https://huggingface.co/api/models` (`automatic-speech-recognition`, `feature-extraction`, `text-generation`, `image-text-to-text`) | `local_model` | Active | Model ID, pipeline task, public status, downloads, likes | Popularity-normalized score (`huggingface_hub_popularity`), `$0` local open-weight option |
| **OpenCommerce (`Agentcard`)** | `https://opencommerce.sh/` (`@agent-cards/commerce-sdk`) | `opencommerce` | Active (Curated) | Physical-retail search & checkout capabilities, Agentcard Vault approval flow | `card_required: true`, merchant monitoring scope |
| **Clouds, GPUs, DeFi & Dev Anchors** | `marc/catalog_builder.py` + `marc/review_enricher.py` (46 anchor services) | `rest`, `graphql`, `x402`, `sdk_cloud`, `sdk_oss`, `cli`, `local_model` | Active | **Clouds/PaaS:** DigitalOcean, Hetzner, Vercel, Railway, Render, Cloudflare Workers, Singularity Compute (`x402`+`mpp`); **GPUs:** Modal, HF Jobs, RunPod, Vast.ai, Lambda; **DBs/Auth/Comms/Secrets:** Supabase, Firebase, Neon, Turso, Convex, Upstash, Better Auth, Clerk, Auth0, Doppler, Twilio, Resend, Stripe, Polar; **DeFi:** Uniswap, Hyperliquid, Jupiter, Meteora, Streamflow, DefiLlama, Helius; **Search/LLMs/CLIs:** Firecrawl, Tavily, Exa, Nebius, OpenRouter, yt-dlp, ffmpeg, Playwright, DuckDB, whisper.cpp | Explicit pricing units, billing cliffs, KYC/card/geo gates, multi-source reviews, zero provider favoritism |

### Trust Signal Separation & Provenance Rules
Every candidate separates `trust` into independent lists with explicit `source`, `scale_max`, `observed_at` UTC timestamps, and pricing units:
- `popularity_signals` (e.g. npm downloads, Zapier usage, Smithery useCount, HF downloads) — never equated with quality
- `adoption_signals` (verified listings, dependents)
- `reputation_signals` (Product Hunt / G2 / AlternativeTo, Reddit/HN reviews, x402 ratings)
- `reliability_signals` (historical success rate, latency)
- `developer_friction_signals` (Stack Overflow unanswered ratios & vote counts)
- `review_status`: explicitly marks `"missing_not_negative"` when reviews are absent so missing evidence is never penalized as negative reputation.

### Sources Probed & Excluded (with Observed Reasons)
- **Glama MCP API (`https://glama.ai/api/mcp/v1/servers`):** Returned `HTTP 401 Unauthorized`.
- **PulseMCP API (`https://api.pulsemcp.com/v0beta/servers`):** Returned `HTTP 410 Gone`.
- **Composio API (`https://backend.composio.dev/api/v3/toolkits`):** Returned `HTTP 401 Unauthorized`.
- **Singularity ERC-8004 Agents:** Excluded per user instruction.

---

## 2. Multi-Source Sentiment, Ratings & Review Enrichment (`marc/review_enricher.py`)

Every foundational competing tool is enriched across **multiple independent review & limitation channels** so MARC learns to weigh real-world drawbacks, pricing cliffs, and cross-source trust evidence rather than marketing descriptions:

1. **Product Hunt, G2, AlternativeTo, and Trustpilot (via Firecrawl `/v2/search`):**
   - Captures real user pros/cons summaries and platform sentiment scores (`producthunt_g2_reviews`).
2. **Reddit Developer Threads (`r/webdev`, `r/SaaS`, `r/Supabase`, `r/Firebase`, `r/LocalLLaMA`, etc.) + Official Pricing/Limits Docs (via Firecrawl `/v2/search`):**
   - Captures free-tier traps (e.g., project auto-pausing), billing card/RBI/Stripe restrictions, rate limits (RPM/TPM), and scaling failure modes (`dev_reviews_firecrawl`).
3. **Stack Overflow API (`https://api.stackexchange.com/2.3/search/advanced`):**
   - Captures real developer friction/rate-limit questions, vote scores, view counts, and whether an accepted answer exists (`stackoverflow_support`).
4. **Hacker News Discussions (`https://hn.algolia.com/api/v1/search`) & Dev.to Articles (`https://dev.to/api/articles`):**
   - Captures high-signal community discussions, migration articles, points, reactions, and comment volume at zero Firecrawl credit cost.
5. **Structured Extraction (via Nebius Token Factory `Qwen/Qwen3-30B-A3B-Instruct-2507`):**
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
- **Synthetic Service Generator (`marc/dataset_synth.py`):** Creates fictional providers, randomized IDs, randomized multi-source rating profiles (`x402_marketplace`, `dev_reviews_firecrawl`, `producthunt_g2_reviews`, `stackoverflow_support`, and unseen synthetic sources like `independent_audit_v3`), randomized pricing/auth specs, and **synthetic/unseen protocols** (`unseen_proto_v9`, `zk_commerce_v2`, `omni_pipe_x`). Includes `nl_only` constraints (`structured_constraints=[]`) and ambiguous `clarify` cases.
- **Nebius Complex Scenario Generator (`marc/nebius_scenarios.py`):** Uses `Qwen/Qwen3-30B-A3B-Instruct-2507` on Nebius Token Factory to author genuinely novel multi-constraint scenarios (conflicting trust, hidden pricing cliffs, 3–4 step parallel/sequential DAGs, NL-only hard constraints, unseen schemas, ambiguous clarification, and adversarial metadata), with every ground-truth label verified deterministically before acceptance.
- **Zero-Leakage Holdout Split:** Entire providers and entire protocols (`opencommerce`, `local_model`, `graphql`, `cloud_azure`, plus unseen synthetic protocols) are strictly isolated in `eval_unseen.jsonl` (`0` shared real providers with `train.jsonl`).
