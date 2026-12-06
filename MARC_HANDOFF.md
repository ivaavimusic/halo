# MARC (Multi-protocol Agentic Reasoning & Commerce) — Engineering & Research Handoff

## Morning report (2026-12-05, overnight run)

1. **Blend rejected, round 3 is final.** All three mixes (alpha 0.3/0.5/0.7) raised single picks, held-out and order consistency but lowered exact match, workflow, abstain, violations, ECE and MMLU (`marc/reports/blend/`). Training has stopped.
2. **Final numbers (round 3, Hub main, weights `ec819b0a`):** exact match 0.932 (base 0.261), violations 1.5%, typed 0.961, typed-decisions test 0.760 (trained on its train split, test untouched), real posted questions 0.585 (GPT-6.1-Terra 0.755), ARC 0.667, MMLU mean 0.476.
3. **Speed:** 0.46 s per decision on an H200 ($0.04 per 1,000), 0.67 s A100, 1.2 s A10G, 3.1 s T4, over 2 min on CPU; Mac M4 16 GB with MLX: 7 s at 4-bit in 3.1 GB (EM 0.92 on the 100 rows vs 0.95 on GPU).
4. **Clean-clone check passed:** fresh clone of `work`, the manifest's run.command exactly as written on one H200: identical to round 3 on all 36 metrics ($0.92). Manifest matches the template keys and types. Secrets scan of repo and history: only false positives (test fixtures, catalog ids); no file over 10 MB.
5. **Docs consistent:** manifest (all points, plus a real-world point), SUBMISSION.md, model card (re-uploaded), writeup (speed table, real-world caveats, r1 vs final, Platforms used), demo pin `ec819b0a`.
6. **Trajectories:** 3 redacted worker sessions at `singularity-layer/MARC-trajectories` (private; never the lead session). Slip: `hf upload` created the repo public; I set it private about a minute later (0 downloads).
7. **Spend.** Tonight $0.92 (the clean reproduce). Since 14:00 UTC 12-04, HF Jobs $17.36: round 3 train 4.50 + eval 1.83, speed runs 2.03, round 4 train 2.42 + eval 1.92, reproduce 0.92, blend 2.83, clean reproduce 0.92. Plus $1.23 of API calls for the real-world set. HF Jobs for the whole month: $46.94, equal to the billing API.
8. **$141 to $111:** Jobs explain only about $9-10 of that window. The rest is not Jobs (the API shows every job): check the billing page for storage (the run bucket), Inference or Spaces, or a reading taken at a different time.
9. **Your to-do:** (a) Modal: add a card and I deploy `marc/demo_modal.py`, or say no and I drop `modal` from partner_tracks and run `marc/demo_hf/` as an HF Space (L4, about $0.80 per awake hour). (b) Paste the Lovable prompt (obsidian `Projects/Halo/Lovable prompt.md`) once the API URL exists. (c) Approve the X post below. (d) Go-ahead for the public fork push + final_review, the writeup Space, making trajectories public, and publishing MARC-realworld.

## Launch kit (prepared, NOT executed)

**(a) Public fork push** (after the go-ahead, the writeup URL and the X post URL exist):
```bash
cd /Users/avigaba/Documents/Development/Halo/halo-private
git fetch origin && git status --short --untracked-files=no      # must be empty
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/work)"      # nothing unpushed
# edit competition/submission.yaml: final_review: true, writeup: "<space url>", finetune.post: "<x url>",
#   partner.url: "<demo url>"; drop "modal" from partner_tracks + SUBMISSION.md if no Modal; keep SUBMISSION.md in step
git add competition/submission.yaml competition/SUBMISSION.md marc/docs/WRITEUP.md
git diff --cached --name-only                                       # only those files
git commit -m "competition: final submission" && git push origin work
git push public work:work && git ls-remote public refs/heads/work   # must equal HEAD
```
Base commit `f08583f6` is in upstream `competition` and an ancestor of `work` (81 commits on top). The branch history includes `MARC_HANDOFF.md` (local paths, no secrets).

**(b) Writeup Space + releases:** DONE 2026-12-06 except the visibility flip: `singularity-layer/MARC-writeup` exists, PRIVATE, built from WRITEUP.md by `marc/hf/writeup_space/build.py` (rebuild + re-upload after any WRITEUP.md edit). The card's Writeup link is committed but the card is NOT re-uploaded: upload it right after the Space goes public. Original steps:
```bash
hf repos create singularity-layer/MARC-writeup --repo-type space --space-sdk static --private
python3 -m markdown -x tables -x fenced_code marc/docs/WRITEUP.md > /tmp/index.html   # body; wrap in a minimal HTML page
hf upload singularity-layer/MARC-writeup marc/docs/WRITEUP.md README.md --repo-type space
hf upload singularity-layer/MARC-writeup <index.html> index.html --repo-type space
# check it logged out, then make public: Space settings, or PUT /api/spaces/<id>/settings {"private": false}
# at submission: PUT /api/datasets/singularity-layer/MARC-trajectories/settings {"private": false}
# MARC-realworld (only after approval): hf repos create singularity-layer/MARC-realworld --repo-type dataset --private,
#   upload ~/wt/marc-rw/realworld.jsonl + disagreements.jsonl + a card, then make public
```
Note: always `hf repos create --private` first; `hf upload` to a missing repo creates it PUBLIC.

**(c) X post draft** (no em dashes; fill the handle and links):
> We trained Singularity-MARC-0.8B with Halo from [White Circle handle]: a 0.8B model that picks which API, MCP server or x402 endpoint an agent should use, builds a workflow from several, or says nothing fits.
> On 1,000 requests with unseen brands: 93.2% exact decisions (base Qwen3.5-0.8B: 26.1%), hard-constraint violations down from 42.3% to 1.5%.
> On 49 fresh real posted questions it gets the decision mode right 69.4% of the time, and frontier models do better, so there is work left.
> 0.46 s per decision on one H200, and it runs in 3 GB on a 16 GB Mac.
> Writeup: <url> Model: https://huggingface.co/singularity-layer/Singularity-MARC-0.8B

**(d) Modal decision:**
- With a card: `modal token new` (founder's login), then `modal deploy marc/demo_modal.py`; open `<url>/health` (about a minute cold); one `/decide` call and check the logged `client.host` is the caller, not a proxy; record the job in the registry; fill `partner.url`, the Lovable prompt and the Platforms used row ($ at launch).
- Without a card: remove `modal` from `partner_tracks` and from SUBMISSION.md and the writeup (Demo, Platforms used); `hf repos create singularity-layer/marc-api --repo-type space --space-sdk docker --private`; upload `marc/demo_hf/{Dockerfile,app.py,ratelimit.py,README.md}` plus `marc/demo/{system_prompt.txt,samples.json,benchmarks.json}`; set hardware to L4 with sleep after 15 min; MANDATORY: after the Space deploys, send one `/decide` call, read the logged `first caller: x-forwarded-for=...` line and set the Space variable `TRUSTED_PROXY_HOPS` so the chosen entry is your own IP (default 1 = rightmost), restart and recheck; only then make it public; URL `https://singularity-layer-marc-api.hf.space`. `marc/demo_hf/app.py` is the same API as the Modal file, untested.

**(e) Lovable:** prompt at obsidian `Projects/Halo/Lovable prompt.md`; replace `MODAL_API_URL` with the API URL from (d).


---

**Last Updated:** 2026-12-02  
**Target Handoff Path:** `/Users/avigaba/Documents/Development/Halo/halo-private/MARC_HANDOFF.md`  
**Repository:** `/Users/avigaba/Documents/Development/Halo/halo-private` (Branch: `work`, Remote: `https://github.com/ivaavimusic/halo-private`, Commit: `fd9d9c0d`)  
**Public Fork:** `https://github.com/ivaavimusic/halo` (Base Commit: `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`)  
**Related Workspace (Read-Only Reference):** `/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio`  
**Earlier High-Level Credit/Plan Note (Parent Dir):** `/Users/avigaba/Documents/Development/Halo/MARC_HANDOFF.md`

---

> [!IMPORTANT]
> **Immediate Priority & Hard Hold on Training:**
> Do **not** start SFT, GRPO, or Stage-2 joint-head training yet. Our immediate priority is designing and validating the highest-quality **behavioural** training dataset possible and resolving every audited bug first:
> 1. Fix the counterfactual grouping bug in `marc/eval_suite.py:117-119`.
> 2. Eliminate synthetic shortcuts (`cost == 0.0` leaking `local_only` NL constraints) and rigid template heuristics (`_soft_utility` linear formula, linear-only 3-step chains).
> 3. Independently verify the `7,900 -> 6,902` dataset delta and clean up the `6,234 -> 10,134` catalog merge discrepancy.
> 4. Fix `scripts/training/marc_joint_decision.py` (`Qwen3_5ForConditionalGeneration` text-only loading + unfreezing/LoRA vs. frozen backbone) and `marc/configs/grpo_qwen35_0.8b_whitecircle.yaml` (real `environment_id`, prompt-only GRPO dataset, single-GPU vs. `vllm_mode: server`).
> 5. Re-run independent dataset quality, ground-truth optimality, evaluation integrity, and HALO eligibility reviews before launching GPU runs.

---

## 1. Project Vision, Objectives & Research Hypotheses

### Vision
Build **MARC (Multi-protocol Agentic Reasoning & Commerce)**: a fast, calibrated, System-1 decision model (~0.8B parameters, base `Qwen/Qwen3.5-0.8B` text-only) capable of making verifiable, constraint-faithful, multi-protocol service selection, DAG workflow composition, abstention, clarification, and trust/economic trade-off decisions across heterogeneous ecosystems (MCP, REST/OpenAPI, GraphQL, x402, CLI tools, cloud APIs, workflow automation nodes, AI models, and DeFi/crypto services).

### Core Objectives
1. **Behavioral Generalization, Not Catalog Memorization ("Train Behavior, Not Marketplace"):** The model must evaluate structured constraints, natural-language requirements, evidence profiles, and candidate schemas **in-context at inference time**, generalizing to completely unseen providers, protocols, endpoints, and reputation sources.
2. **Protocol & Provider Neutrality:** Balanced representation across protocols, categories, and provider sizes—explicitly including smaller and lesser-known competitors alongside AWS/GCP/Azure/Cloudflare, and strictly enforcing **zero favoritism toward Singularity Layer / Event Horizon Labs services**.
3. **Principled Multi-Signal Trust Reasoning:** Explicitly decouple **popularity**, **adoption**, **reputation**, **reliability**, and **developer friction**, preserving source attribution, timestamps, rating scales, and pricing units. **Missing review data must never be treated as negative reputation.**
4. **Hard vs. Soft Constraint Separation & Safe Abstention:** Hard feasibility constraints are non-negotiable (`0%` target violation rate); infeasible, underspecified, or adversarially manipulated candidate sets must trigger `abstain` or `clarify` rather than hallucinated picks.
5. **HALO Competition Submission (`ft-hf` track):** Deliver a reproducible 2-stage post-training pipeline executed inside the unmodified **Halo 1.3.0** framework/container before the **Dec 10, 2026 (23:59 CET)** cutoff.

### Core Research Hypotheses
- **H1 (Two-Stage Conditioning):** Combining Halo Stage-1 RL/post-training (`SFT` + online `GRPO` with White Circle policy compliance) with a Stage-2 permutation-invariant `MARCJointHead` yields higher counterfactual consistency and lower calibration error (`ECE`/`Brier`) than pure generative prompting or naive autoregressive classification at `0.8B` scale.
- **H2 (Constraint-First + Evidence-Grounded Training):** Explicitly contrasting `single`, `workflow` (multi-service DAGs), `abstain`, and `clarify` modes over unseen-provider counterfactual pairs teaches transferable commerce decision rules rather than popularity bias or synthetic cost shortcuts.
- **H3 (System-1 Latency/Accuracy Pareto):** A specialized `0.8B` text-only Qwen3.5 backbone with a structured joint decision head can rival or outperform larger general/System-1 peers (`Jev`, `Laya`, `Kev`, `CLEF`, `CLEF-Flash`, `xMESH`) on commerce-specific constraints, unseen-provider generalization, abstention, and cost/latency.

---

## 2. Implementation Status Legend

Throughout this document, every component is tagged with its verified state as of commit `fd9d9c0d`:
- **`[IMPLEMENTED & TESTED]`**: Code exists on `work` and passed CPU/PyTorch unit checks (`tests/cpu/test_marc_*.py` or `wan2gp` env).
- **`[IMPLEMENTED, UNTESTED]`**: Code/configs exist on `work` but have **not** been executed end-to-end (notably all GPU/Halo/White Circle training & live inference paths).
- **`[KNOWN BUG / LIMITATION]`**: Verified defect, shortcut, data anomaly, or eligibility risk found during recent audits.
- **`[PROPOSED / PENDING]`**: Designed or scoped in discussion/research, not yet built or executed.

---

## 3. Architectural Decisions & Relationship to xMESH

### Existing xMESH Architecture (`/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio`)
- **HuggingFace Artifact Inspected:** `singularity-layer/Singularity-xMESH-0.8B` (Apache-2.0).
- **Architecture:** Built on `Qwen3_5ForConditionalGeneration` with a `Clef`-style `joint_head`.
- **Workspace Reference Files Inspected (Read-Only):**
  - `/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio/.agents/DiscussionRoom/work/2026-10-19-claude-xmesh-release-page.md`
  - `/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio/singularity/scripts/discover_marketplace.py`
  - `/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio/src/app/api/marketplace/route.ts` (L1–120)
  - `/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio/src/app/api/marketplace/agents/route.ts` (L1–60)
  - `/Users/avigaba/Documents/Development/EventHorizonLabs/x402Studio/SGLCompute_Backend/README.md` (L1–80) & `CLOUDFLARE_DOMAINS.md` (L1–60)
- **Relationship to MARC:**
  - xMESH demonstrated single-pass System-1 decision-making with a `joint_head` on `Qwen3.5-0.8B` inside the Event Horizon Labs / Singularity ecosystem.
  - MARC generalizes that direction away from ecosystem-specific assumptions toward: (a) strict provider/protocol neutrality (`21+` registries), (b) explicit hard-vs-soft constraint predicates and counterfactual pairs, (c) multi-service DAG composition (`workflow`) plus `abstain`/`clarify` action modes, (d) multi-signal real-world trust reasoning (`popularity`, `adoption`, `reputation`, `reliability`, `developer_friction`), and (e) full compliance with Halo 1.3.0 (`sft` + `grpo` + Halo-native Stage-2 script).

### Key Architectural Justifications
1. **Why `Qwen/Qwen3.5-0.8B` + `text_only_model: true`:** Fits comfortably in Halo's System-1 / fast-edge footprint, supports dense `qwen3_5_text` stripping of vision weights cleanly (`agent-docs/models/qwen3_5.md`), and enables direct apples-to-apples comparison with `Singularity-xMESH-0.8B` and `kev-0.8b`.
2. **Why Two-Stage Halo Hybrid (Stage 1 SFT/GRPO -> Stage 2 `MARCJointHead`):**
   - Stage 1 aligns the backbone to follow structured commerce policies, natural-language constraints, and White Circle safety/anti-manipulation rules.
   - Stage 2 attaches a permutation-invariant candidate scoring/decision head (`MARCJointHead`) for single-pass calibrated scoring (`ECE`/`Brier`), hard-violation filtering, and decision mode selection.
3. **Why Custom External Inference Runtime / CF Worker WASM Was Deferred:** Scoped out of the 8-day Halo sprint (`Dec 2 – Dec 10`); competition judging runs inside Halo's unmodified 1.3.0 Docker image.

---

## 4. Complete MARC Architecture & Halo Training Stages

### Stage 1A: Supervised Fine-Tuning (`[IMPLEMENTED, UNTESTED]`)
- **Config:** [`marc/configs/sft_qwen35_0.8b.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/configs/sft_qwen35_0.8b.yaml) (48 lines).
- **Target Trainer:** Halo `sft.py` (`Qwen/Qwen3.5-0.8B`, `text_only_model: true`).
- **Status:** Untested; requires Linux/CUDA GPU inside Halo 1.3.0 environment.

### Stage 1B: Online GRPO + White Circle Policy Rewards (`[IMPLEMENTED, UNTESTED]` — `[KNOWN BUG]`)
- **Config:** [`marc/configs/grpo_qwen35_0.8b_whitecircle.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/configs/grpo_qwen35_0.8b_whitecircle.yaml) (51 lines).
- **Policies:** [`marc/configs/whitecircle_policies.json`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/configs/whitecircle_policies.json) (20 lines).
- **Scorer Reference:** [`halo/rewards/scorers/whitecircle.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/halo/rewards/scorers/whitecircle.py) (`WHITECIRCLE_API_KEY`, `POST /api/events`).
- **Blocking Bugs in GRPO Config:**
  1. Uses placeholder `environment_id: your_environment_id` — no White Circle environment has been created or synced with `whitecircle_policies.json`.
  2. Points `dataset:` to `data/marc/train.jsonl`, which contains full assistant turns; Halo's `scripts/training/grpo/online.py` requires **prompt-only** rows.
  3. Sets `vllm_mode: server`, which requires `2+` GPUs (incompatible with single-GPU runs unless switched to colocate/standard generation).

### Stage 2: Joint Decision Head (`MARCJointHead`) (`[IMPLEMENTED & PARTIALLY TESTED]` — `[KNOWN BUG]`)
- **Head Module:** [`marc/joint_decision.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/joint_decision.py) (132 lines) `[IMPLEMENTED & TESTED on CPU PyTorch]`.
  - Verified in `wan2gp` Python 3.10 PyTorch: `permutation_max_drift = 2.9802322387695312e-08` and finite `loss = 1.9387418031692505`.
- **Training Script:** [`scripts/training/marc_joint_decision.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/scripts/training/marc_joint_decision.py) (264 lines) `[IMPLEMENTED, UNTESTED ON GPU]`.
  - Key symbols: imports `AutoModelForCausalLM, AutoTokenizer` (L19), initializes `backbone` and freezes all backbone parameters via `p.requires_grad_(False)` (L160–163), `encode_dataset(rows)` (L174).
  - **Blocking Architectural Bugs (`scripts/training/marc_joint_decision.py:19, 160-163`):**
    1. **Multimodal Loader Mismatch:** Calls `AutoModelForCausalLM.from_pretrained(args.model, ...)`. `Qwen/Qwen3.5-0.8B` natively uses `Qwen3_5ForConditionalGeneration` (multimodal vision+text); per [`agent-docs/models/qwen3_5.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/agent-docs/models/qwen3_5.md), Halo provides `load_base_model(..., text_only=True)` to strip the vision tower cleanly. Using `AutoModelForCausalLM` directly against an unmodified Qwen3.5 checkpoint is untested and risks weight-loading failure.
    2. **Frozen Backbone Mean Pooling:** Freezing all parameters (`p.requires_grad_(False)`) before mean-pooling hidden states prevents joint representation fine-tuning (or LoRA adaptation) of the `0.8B` backbone for candidate/constraint discrimination.

### Orchestration Script (`[IMPLEMENTED, UNTESTED]`)
- [`marc/run_marc_pipeline.sh`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/run_marc_pipeline.sh) (33 lines): Untested end-to-end; cannot run on macOS (no CUDA GPU).

---

## 5. Repository Structure & File Inventory

All custom MARC files live inside `/Users/avigaba/Documents/Development/Halo/halo-private/`:

| File Path | Lines | Purpose | Verified Status |
| :--- | :--- | :--- | :--- |
| [`marc/__init__.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/__init__.py) | 25 | Package exports | `[IMPLEMENTED & TESTED]` |
| [`marc/schema.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/schema.py) | 368 | Service, evidence, constraint, DAG workflow, and decision schemas | `[IMPLEMENTED & TESTED]` |
| [`marc/catalog_builder.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/catalog_builder.py) | 1153 | Multi-registry ingestion (21 sources) and normalization | `[IMPLEMENTED & TESTED]` (merge anomaly on enrichment side; see §7) |
| [`marc/review_enricher.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/review_enricher.py) | 423 | Firecrawl v2 + HN/Reddit/SO/Dev.to + Nebius signal extraction | `[IMPLEMENTED, PARTIALLY RUN]` (only `65` services enriched) |
| [`marc/dataset_synth.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/dataset_synth.py) | 656 | Train/eval split (`split_catalog` L269), `_soft_utility` (L52), scenario synthesis | `[IMPLEMENTED & TESTED]` — `[KNOWN SHORTCUTS & RIGIDITY]` |
| [`marc/nebius_scenarios.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/nebius_scenarios.py) | 332 | LLM-generated complex scenario synthesis & strict validation | `[IMPLEMENTED, PARTIALLY RUN]` (`30/90` acceptance rate) |
| [`marc/eval_suite.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/eval_suite.py) | 211 | Metrics, counterfactual check (`L117-119`), `naive_popularity_baseline` (`L152`), `deterministic_constraint_baseline` (`L167`) | `[IMPLEMENTED & TESTED]` — `[KNOWN BUG L117-119]` |
| [`marc/joint_decision.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/joint_decision.py) | 132 | `MARCJointHead` permutation-invariant scorer | `[IMPLEMENTED & TESTED]` (CPU PyTorch in `wan2gp`) |
| [`scripts/training/marc_joint_decision.py`](file:///Users/avigaba/Documents/Development/Halo/halo-private/scripts/training/marc_joint_decision.py) | 264 | Halo-native Stage-2 training entrypoint (`encode_dataset` L174) | `[IMPLEMENTED, UNTESTED ON GPU]` — `[KNOWN LOADER/FREEZE BUG]` |
| [`marc/configs/sft_qwen35_0.8b.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/configs/sft_qwen35_0.8b.yaml) | 48 | Halo SFT config for `Qwen/Qwen3.5-0.8B` | `[IMPLEMENTED, UNTESTED]` |
| [`marc/configs/grpo_qwen35_0.8b_whitecircle.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/configs/grpo_qwen35_0.8b_whitecircle.yaml) | 51 | Online GRPO + White Circle config | `[IMPLEMENTED, UNTESTED]` — `[BLOCKING CONFIG BUGS]` |
| [`marc/configs/whitecircle_policies.json`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/configs/whitecircle_policies.json) | 20 | White Circle behavioral policy definitions | `[IMPLEMENTED, UNTESTED]` |
| [`marc/run_marc_pipeline.sh`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/run_marc_pipeline.sh) | 33 | End-to-end shell runner for SFT -> GRPO -> Stage 2 | `[IMPLEMENTED, UNTESTED]` |
| [`marc/docs/DATA_SOURCES.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/docs/DATA_SOURCES.md) | 81 | Documentation of catalog data sources | `[DOC]` |
| [`marc/docs/PIPELINE_AND_ARCHITECTURE.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/docs/PIPELINE_AND_ARCHITECTURE.md) | 84 | Documentation of MARC pipeline & design | `[DOC]` |
| `tests/cpu/test_marc_{schema,catalog,dataset_synth,eval,joint_head}.py` | — | CPU unit test suite | `8 passed, 1 skipped` in base `python3.13`; `joint_head` checked in `wan2gp` |
| [`competition/SUBMISSION.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/competition/SUBMISSION.md) & [`competition/submission.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/competition/submission.yaml) | 45 / 165 | Competition registration (`ft-hf`, `Qwen/Qwen3.5-0.8B`, acknowledgment) | `[REGISTERED; FINETUNE FIELDS PENDING]` |

**Gitignored Artifacts on Disk (`data/` & `.env`):**
- `.gitignore` (L1–116) excludes `/data/`, `.env`, `.env.*`, `checkpoints/*`, `/out/`, `/trajectories/`.
- `data/catalog/raw_catalog.jsonl` (`6,234` rows, `7.0M`)
- `data/catalog/enriched_catalog.jsonl` (`10,134` rows, `12M`)
- `data/marc/train.jsonl` (`6,902` rows, `95M`)
- `data/marc/train_nebius.jsonl` (`22` rows, `289K`)
- `data/marc/eval_unseen.jsonl` (`948` rows, `13M`)
- `data/marc/eval_nebius_unseen.jsonl` (`8` rows, `114K`)

---

## 6. Data Sources, Catalog Structures & Enrichment Methodology

### Raw Catalog (`data/catalog/raw_catalog.jsonl`: `6,234` rows, `7.0M`)
Ingested across **21 sources** by `marc/catalog_builder.py`:
- `curated_foundation`: `29`
- `singularity_x402`: `22`
- `coinbase_bazaar_x402`: `600`
- `smithery_mcp`: `258`
- `npm_mcp`: `248`
- `public_apis`: `600`
- `graphql_apis`: `68`
- `official_mcp`: `13`
- `awesome_mcp`: `600`
- `awesome_cli`: `400`
- `awesome_ai_agents`: `214`
- `zapier_apps`: `600`
- `aws_services`: `276`
- `gcp_apis`: `404`
- `azure_services`: `93`
- `cloudflare_services`: `80`
- `n8n_nodes`: `299`
- `pipedream_components`: `500`
- `apis_guru`: `600`
- `openrouter_models`: `250`
- `huggingface_local_models`: `80`

> [!NOTE]
> **Action Item on Requested Providers:** The user explicitly asked to ensure inclusion of **DigitalOcean, Hetzner, Vercel, Railway, Uniswap, Hyperliquid, Doppler, Meteora, Jupiter, Streamflow, Render, RunPod, Vast.ai, Lambda, Twilio, Stripe, and crypto/DeFi APIs**, plus smaller/lesser-known providers, while preserving endpoint-level capabilities & schemas inside product-level groupings. Audit `marc/catalog_builder.py` and `raw_catalog.jsonl` directly to confirm which of these are represented as dedicated connectors vs. subsets inside `apis_guru`/`public_apis`/`curated_foundation` vs. missing.

### Enrichment Methodology (`marc/review_enricher.py`)
- Multi-source evidence enrichment attaches a `real_world_profile` structure separating independent trust dimensions: `popularity`, `adoption`, `reputation`, `reliability`, `developer_friction`, alongside source attribution, timestamps, rating scales, and pricing units.
- **Sources Queried:** Firecrawl v2 search (Product Hunt, G2, AlternativeTo, Trustpilot, Reddit, official docs) + HN Algolia + StackOverflow v2.3 + Dev.to, structured via Nebius extraction.
- **Explicit Policy Enforced:** ERC-8004 agent items were removed per user instruction. Missing review evidence must **not** be coerced into low/negative reputation scores.

---

## 7. Dataset Generation, Schemas, Distributions & Validation

### Decision Schema (`marc/schema.py`)
- Outputs distinguish four decision modes:
  - `single` — select one service candidate matching all hard constraints and best optimizing soft preferences/evidence.
  - `workflow` — compose a multi-service DAG pipeline matching sequence/capability requirements.
  - `abstain` — refuse selection when hard constraints cannot be satisfied, evidence is critically absent/contradictory, or candidate metadata exhibits adversarial manipulation.
  - `clarify` — ask for disambiguation when user intent or hard bounds are genuinely underspecified.
- Enforces separation between structured hard constraints, structured soft preferences, natural-language constraints, and evidence signals.

### Split Isolation (`marc/dataset_synth.py:269`)
- `split_catalog(catalog, seed=42)` creates disjoint provider-level/protocol-level splits.
- `data/marc/eval_unseen.jsonl` (`948` rows) has **`0` shared real providers** with `data/marc/train.jsonl` (`6,902` rows).

### Current Dataset Statistics (`data/marc/`)
- **Training (`data/marc/train.jsonl`: `6,902` rows, `95M`):**
  - `single`: `4,109` (`59.53%`)
  - `abstain`: `1,331` (`19.28%`)
  - `workflow`: `960` (`13.91%`)
  - `clarify`: `480` (`6.95%`)
  - Plus `22` Nebius complex rows merged from `data/marc/train_nebius.jsonl` (`289K`) — (`6,880` synthetic template rows + `22` Nebius rows = `6,902`).
- **Unseen Evaluation (`data/marc/eval_unseen.jsonl`: `948` rows, `13M`):**
  - `single`: `569` (`60.02%`)
  - `abstain`: `181` (`19.09%`)
  - `workflow`: `120` (`12.66%`)
  - `clarify`: `70` (`7.38%`)
  - Plus `8` Nebius complex rows merged from `data/marc/eval_nebius_unseen.jsonl` (`114K`) — (`940` synthetic rows + `8` Nebius rows = `948`).

### Nebius Complex Scenario Generation (`marc/nebius_scenarios.py`)
- **Run 1 (`max_tokens=1600`):** `0%` pass rate (100% failed with `JSONDecodeError` due to output truncation).
- **Run 2 (`max_tokens=3200`, compact JSON):** `30 / 90` (`33.3%`) accepted overall (`22 / 60` train, `8 / 30` eval).
- **Primary Rejection Reasons from Strict Validator:**
  1. Malformed JSON / unsupported constraint operators.
  2. Proposed `selected_services` violating the scenario's own hard constraints.
  3. Invalid DAG structures in `workflow` scenarios.
  4. Inconsistent `abstain` ground-truth labels where a feasible candidate actually existed (or vice versa).

---

## 8. Audited Shortcomings, Bugs, Leaks & Ground-Truth Risks

Every item below was verified in the codebase or dataset on disk during the pre-training audit:

### 1. Evaluator Counterfactual Grouping Bug (`[KNOWN BUG]`)
- **Location:** [`marc/eval_suite.py:117-119`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/eval_suite.py#L117-L119)
- **Bug:** `if "_cf_" in rid: group_key = "_".join(rid.split("_")[:3])` splits IDs like `eval_unseen_cf_<g>_*` using only the first 3 underscore tokens, collapsing **all** counterfactual groups into a single key `"eval_unseen_cf"` instead of `[:4]` (`"eval_unseen_cf_<g>"`).
- **Impact:** Reported `counterfactual_group_consistency: 0.0` for `deterministic_constraint_baseline` even though individual counterfactual slice accuracies were `loose: 88/90`, `abstain: 90/90`, `tight: 43/45`, `nl_tight: 43/45`.

### 2. Synthetic Shortcut in Natural-Language-Only Constraints (`[KNOWN BUG]`)
- **Location:** [`marc/dataset_synth.py:348, 390, 431`](file:///Users/avigaba/Documents/Development/Halo/halo-private/marc/dataset_synth.py#L348)
- **Bug:** In `nl_only` and `nl_only_constraints` scenarios requiring `local_only`, the target `local_only` candidate also happened to have the **lowest cost (`cost = 0.0`)**.
- **Impact:** `deterministic_constraint_baseline` has **no NL constraint parser**, yet scored **`60/60`** on these cases purely by picking the cheapest candidate (`cost = 0.0` shortcut). Any model trained on these rows can ignore the natural-language constraint text and cheat via cost minimization.

### 3. Over-Reliance on Rigid Templates & Linear Utility (`[KNOWN LIMITATION]`)
- **Overwhelming Template Ratio:** `6,880 / 6,902` (`99.68%`) of `train.jsonl` comes from Python rule/template generation; only `22` rows (`0.32%`) are LLM-synthesized Nebius complex scenarios.
- **Linear Utility Ground Truth (`marc/dataset_synth.py:52`):** `_soft_utility(cand, soft_prefs, req_caps)` computes ground-truth rankings via fixed linear heuristic weights (`cost * -12`, `rep * 1.6`, `rel * 2.0`, `cliffs * -0.2`). This checks validity against one hand-coded linear formula rather than genuine multi-objective commerce optimality (non-linear trade-offs, risk-adjusted SLAs, domain-dependent weights, missing vs. conflicting evidence).
- **Linear-Only Workflows:** All `960` template `workflow` training examples are fixed 3-step linear chains rather than branching/diamond/parallel DAG topologies.

### 4. Sparse Real-World Trust Evidence (`[KNOWN LIMITATION]`)
- Only **`65 / 10,134` (`0.64%`)** catalog services actually have an enriched `real_world_profile`.
- **Risk:** A model trained on `0.64%` dense multi-source trust coverage and `99.36%` minimally enriched metadata risks overfitting to synthetic confidence/missingness templates rather than learning nuanced real-world trust conflict resolution.

### 5. Unexplained Dataset Shrinkage (`7,900 -> 6,902`) & Enriched Catalog Bloat (`6,234 -> 10,134`)
- **Unresolved Audit Question #1 (`7,900 -> 6,902`):** Prior to commit `fd9d9c0d`, an earlier synthetic build produced `7,900` train examples; post-audit regeneration produced `6,902` (`6,880` synth + `22` Nebius). Exact per-slice diff between the old `7,900` snapshot and current `6,902` file was **not** captured before overwrite and should be reconstructed from git history (`c197c3e4` / `5492a453` vs `fd9d9c0d` in `marc/dataset_synth.py`) before trusting class balance.
- **Catalog Merge Discrepancy:** `data/catalog/enriched_catalog.jsonl` (`10,134` rows) is larger than `data/catalog/raw_catalog.jsonl` (`6,234` rows) because running `review_enricher.py` with `--max-anchors 0` merged an older `6,559`-row enriched snapshot with newer raw items rather than enriching purely from the clean current raw catalog.

### 6. Deterministic Baseline Coverage Gaps (`marc/eval_suite.py:167`)
- `deterministic_constraint_baseline` only emits `single` or `abstain` — zero workflow DAG planner (`workflow_exact_match: 0.0`), zero `clarify` handling (`0/70`), and zero NL constraint extraction. It achieves `0.7658` overall EM only because `single` + `abstain` comprise `~79%` of `eval_unseen.jsonl` and template patterns are uniform.

### 7. Training Pipeline Bugs & HALO Compatibility Risks
- `scripts/training/marc_joint_decision.py:19, 160-163` uses `AutoModelForCausalLM` instead of Halo's `load_base_model(..., text_only=True)` on `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForConditionalGeneration`), freezes the entire backbone, and has never run on GPU.
- `marc/configs/grpo_qwen35_0.8b_whitecircle.yaml` has placeholder `environment_id: your_environment_id`, non-prompt-only `dataset: data/marc/train.jsonl`, and `vllm_mode: server`.
- Neither `train` nor `eval_unseen` is pushed to HuggingFace Hub yet, and `competition/submission.yaml` still needs final `finetune` metadata before submission.

---

## 9. Baseline Measurements & Existing Test Results

### Baseline Evaluations on `data/marc/eval_unseen.jsonl`
| Baseline | Dataset Size Run | Overall EM | Raw Hard Violation | Workflow EM | Adversarial Robustness | CF Consistency | Abstention Prec / Rec | ECE / Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `naive_popularity_baseline` (`marc/eval_suite.py:152`) | `940` rows (pre-Nebius merge) | `0.1979` | `0.5298` | `0.0000` | `0.0417` | *not recorded* | *not recorded* | `0.5521` / `0.4636` |
| `deterministic_constraint_baseline` (`marc/eval_suite.py:167`) | `948` rows (with 8 Nebius rows) | `0.7658` | `0.0000` | `0.0000` | `0.8667` | `0.0000` *(L117-119 bug)* | `0.9837` / `1.0000` | `0.0439` / `0.1774` |

*(Counterfactual slice passes for deterministic baseline before bug collapse: `loose: 88/90`, `abstain: 90/90`, `tight: 43/45`, `nl_tight: 43/45`.)*

### Unit Tests Observed
- Command in base `python3.13`: `pytest tests/cpu/test_marc_*.py` -> **`8 passed, 1 skipped in 0.91s`** (`test_marc_joint_head.py` skipped because `torch` is absent in base `python3.13`).
- `MARCJointHead` check in `wan2gp` conda env (`python3.10` with CPU PyTorch): passed (`permutation_max_drift: 2.9802322387695312e-08`, `loss: 1.9387418031692505`).

---

## 10. Git History, Branch State & Task Tracker

### Git Status & History (`ivaavimusic/halo-private`, Branch: `work`)
- `base_commit`: `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
- `6090566c` — `competition: record acknowledgment and ft-hf MARC track`
- `c197c3e4` — `marc: extensible schema, multi-registry catalog, Firecrawl reviews, dataset synth, evals, and Halo 2-stage configs`
- `5492a453` — `marc: add AWS/GCP/Azure/Cloudflare, Zapier/n8n/Pipedream, DeFi, StackOverflow/Dev.to, and missing-vs-negative trust splits`
- `fd9d9c0d` (`HEAD -> work, origin/work`) — `marc: audit fixes, zero-leakage eval expansion, deterministic baseline, and Nebius complex scenarios`

### Task Status Summary
- **Completed:**
  - Halo repo initialization (`setup.sh --yes`), acknowledgment & `competition/submission.yaml` / `SUBMISSION.md` registration.
  - `.env` setup with `NEBIUS_API_KEY`, `FIRECRAWL_API_KEY`, `WHITECIRCLE_API_KEY` (verified gitignored).
  - Core schemas, 21-source catalog builder, Firecrawl+community review enricher, initial synth/eval suite, CPU unit tests, `MARCJointHead` math verification, and initial Nebius scenario pipeline.
  - Pre-training dataset/code audit and peer model survey.
- **Partially Completed:**
  - Real-world review enrichment (`65` services enriched out of `10,134`; merge issue present).
  - Nebius complex scenario synthesis (`22` train + `8` eval validated; needs schema/prompt tightening to raise `33.3%` acceptance and cover far higher diversity).
  - Credit onboarding across GPU/compute providers (see §12).
  - Stage-1 & Stage-2 Halo training integration (configs & scripts written, untested on GPU, 2 known blocking bugs).
- **Pending (Pre-Training Gate First):**
  1. Fix `eval_suite.py:117-119` counterfactual grouping & upgrade `deterministic_constraint_baseline` to test/diagnose DAG + NL + `clarify` cleanly.
  2. Cleanly rebuild `enriched_catalog.jsonl` from verified `raw_catalog.jsonl` (fixing `--max-anchors 0` legacy bloat) and audit provider coverage for all user-requested providers (DigitalOcean, Hetzner, Vercel, Railway, Uniswap, Hyperliquid, Doppler, Meteora, Jupiter, Streamflow, Render, RunPod, Vast.ai, Lambda, Twilio, Stripe, crypto/DeFi).
  3. Expand real-world trust/review enrichment well beyond `65` services using remaining Firecrawl/Nebius budget, preserving multi-signal separation and missing-vs-negative rules.
  4. Remove synthetic `cost=0.0` shortcuts in `nl_only`/`nl_only_constraints`, diversify ground-truth utility beyond fixed linear `_soft_utility`, introduce branching/parallel DAG workflows, and scale Nebius/LLM-generated hard scenarios (conflicting trust, unseen protocols, ambiguity/abstention, adversarial metadata).
  5. Independently verify zero dataset leakage, balanced capability coverage, and exact `7,900 -> 6,902` lineage.
  6. Fix `marc_joint_decision.py` (`load_base_model(..., text_only=True)` + trainable/LoRA strategy) and `grpo_qwen35_0.8b_whitecircle.yaml` (real White Circle `environment_id`, prompt-only dataset, GPU topology).
  7. Push final datasets to HF Hub, run smoke + full training on cloud GPUs inside Halo 1.3.0 container, and benchmark against System-1 peers (`xMESH`, `Kev`, `CLEF`, `CLEF-Flash`, `Laya`, `Jev`).
  8. Complete `competition/submission.yaml` (`finetune` command, Hub dataset IDs, final model ID) & push final submission before cutoff.

---

## 11. HALO Competition Requirements, Deadlines & Eligibility

- **Submission Cutoff:** **December 10, 2026 at 11:59 PM CET** (**December 11, 2026 at 4:29 AM IST**).
- **Track:** `ft-hf` (`partner_tracks: [firecrawl, nebius, white-circle, lovable]`, `extra: {model: "Qwen/Qwen3.5-0.8B", project: "MARC"}`).
- **Acknowledgment:** Recorded `@ivaavimusic, 2026-12-02` for all 5 required items in `AGENTS.md`.
- **Schema Integrity:** `competition/submission.yaml` must keep all 20 schema keys matching `halo/competition:competition/submission.yaml`.
- **Critical Eligibility Constraints (`AGENTS.md` / Terms §4.2):**
  1. **Unmodified Halo 1.3.0 Runtime:** Top-5 finalists are re-verified/re-run on an unmodified Halo 1.3.0 Docker image with **no `pip install` allowed**. Any custom packages break eligibility. Stage 1 (`sft.py`, `grpo/online.py`) and Stage 2 (`scripts/training/marc_joint_decision.py` + `marc/joint_decision.py`) must run purely on baked-in dependencies (`torch`, `transformers`, `safetensors`, etc.).
  2. **One-Command Reproducibility:** Must be retrainable via a single `finetune.command` referencing public HuggingFace datasets (`finetune.dataset` and `finetune.eval_data` published on HF Hub prior to cutoff).
  3. **No External Standalone Heads:** Training a custom head outside Halo violates `Terms §4.2`. Stage 2 **must** stay integrated inside Halo's `scripts/training/` workflow.
  4. **Halo Tip Watchout:** `Dec 2, 06:27` upstream `AGENTS.md` update added Muse Glimmer/Spark & Inkling collator notes — check upstream Halo conventions before finalizing SFT/GRPO YAML fields.

---

## 12. Infrastructure, Compute Credits, API Providers & Budget Constraints

- **Account Identity:** Email `ivaavi@ehlabs.xyz`, GitHub `ivaavimusic`.
- **Secret Handling:** Actual keys live exclusively in `.env` (gitignored). Required env variable names:
  - `NEBIUS_API_KEY`
  - `FIRECRAWL_API_KEY`
  - `WHITECIRCLE_API_KEY`
  - `HF_TOKEN` *(needed for HuggingFace Hub pushes/training)*
- **Available / Active Credits:**
  - **Firecrawl:** `10,857` remaining credits (`10,000` initial + plan credits).
  - **White Circle:** `$500`.
  - **Nebius Token Factory:** `$100`.
  - **Lovable:** `100` credits (Pro, with Free downgrade scheduled).
- **Pending / Waiting Approval:**
  - **HuggingFace:** `150` credits (account created under `ivaavi@ehlabs.xyz`, waiting on email/org invite).
  - **NVIDIA Brev:** `$100` GPUs (account created; redemption opens **Thursday, Dec 4**).
  - **Baseten:** `$200` (submitted; under 24h account review).
  - **Nebius Builders:** `+$25/$25` (under 2-day review).
  - **Mistral:** `$100` + 2mo Pro (billing saved; waiting on batch email).
- **Paused / Blocked / Avoid Relying On:**
  - **OpenAI (`$100`) & OpenRouter (`$15`):** Paused per `competition@email.whitecircle.ai`.
  - **Modal (`$200` GPUs):** Workspace `ivaavimusic`, blocked by Stripe declining Indian Visa/forex/Revolut cards; support emailed (`billing@modal.com` / `support@modal.com`).
  - **Meta (`$100`):** Not started; requires card hold; deadline Dec 9, 3 PM PST.

---

## 13. Proposed Benchmarking Methodology (`[PROPOSED]` — Not Yet Executed)

### Target Peer Systems Investigated
| Model / System | Type / Source | License / Access | Notes / Compatibility |
| :--- | :--- | :--- | :--- |
| `singularity-layer/Singularity-xMESH-0.8B` | HuggingFace (`Qwen3_5ForConditionalGeneration` + Clef `joint_head`) | Apache-2.0 | Direct 0.8B architectural sibling |
| `jaredpalmer/kev-0.8b` (+ `kev-4b`, `kev-9b`) | HuggingFace (`Qwen/Qwen3.5-0.8B-Base` LoRA) | Apache-2.0 | System-1 typed decision baseline at exact `0.8B` size |
| `Cloudflare/clef` (27B), `clef-flash` (`Qwen/Qwen3.5-9B`), `clef-omni` | HuggingFace | Apache-2.0 (`clef-flash`) | Larger System-1 reference tier |
| `convaiinnovations/laya` (`LayaTypedDecisions`) + `laya-typed-decisions` | HuggingFace / PyPI (`pip install laya`) | Apache-2.0 | Dedicated System-1 typed decision library |
| `Jev` (`typesafe.ai`) | Proprietary API | API key required | Closed System-1 commercial peer *(key availability unresolved)* |

### Benchmarks to Run
1. **Commerce-Specific Evaluation (`data/marc/eval_unseen.jsonl` + clean expanded suite):** Zero-leakage unseen providers, protocols, counterfactual groups, workflows, abstention/clarification, and adversarial metadata.
2. **Public Typed-Decision Benchmarks:**
   - `LocalLLaMA/typed-decisions`
   - `pngwn/typed-decisions`
   - `pngwn/typed-decisions-v2`
   - `ericlewis/cybersec-typed-decisions`

### Fair Comparison Protocol (`[PROPOSED]`)
- Feed **identical evidence profiles, candidate sets, hard/soft constraint predicates, and budget limits** into all evaluated models (translating schema format monotonically via thin per-model prompt/head adapters without altering semantic inputs).
- Measure all models across 10 axes:
  1. Decision accuracy (overall EM & per-mode EM)
  2. Joint decision consistency & **fixed** counterfactual group consistency
  3. Workflow composition exact/structural DAG match
  4. Trust & conflicting-evidence reasoning accuracy
  5. Unseen-provider & unseen-protocol generalization
  6. Abstention precision / recall & `clarify` appropriateness
  7. Confidence calibration (`ECE`, `Brier score`)
  8. Inference latency (p50 / p95 ms per decision)
  9. Peak VRAM / RAM memory consumption
  10. Estimated inference cost per 1M decisions

*(Important for Competition Compliance: Keep third-party evaluation packages like `laya` strictly in a separate benchmarking environment—never add them as runtime dependencies inside the Halo 1.3.0 submission training/eval script.)*

---

## 14. Relevant Docs & Halo References

Inside `/Users/avigaba/Documents/Development/Halo/halo-private/`:
- [`AGENTS.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/AGENTS.md) (L1–160) — Competition rules, setup checks, Halo 1.3.0 container rules, Muse/Inkling notes.
- [`README.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/README.md) (L1–60) — Dates, setup instructions, changes since Dec 1.
- [`agent-docs/models/README.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/agent-docs/models/README.md) & [`agent-docs/models/qwen3_5.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/agent-docs/models/qwen3_5.md) — `qwen3_5` / `qwen3_5_text`, `text_only_model: true` usage.
- [`agent-docs/training-methods/classification.md`](file:///Users/avigaba/Documents/Development/Halo/halo-private/agent-docs/training-methods/classification.md) & `reward-modeling.md` — Halo classification & `transformers 5.24` Qwen3.5 `SequenceClassification` support.
- Reference Halo configs:
  - [`examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml)
  - [`examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml)
  - [`examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-dapo-math.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-dapo-math.yaml)
  - [`examples/classification/qwen3_5/clf-qwen3.5-9b-mage.yaml`](file:///Users/avigaba/Documents/Development/Halo/halo-private/examples/classification/qwen3_5/clf-qwen3.5-9b-mage.yaml)
- External papers/specs inspected: `Singularity-xMESH-0.8B`, `kev`, `clef`/`clef-flash`, `laya`, `Jev` (`typesafe.ai`), `typed-decisions` HuggingFace datasets.

---

## 15. Environment Setup & Reproduction Commands

### Local Environment Notes
- **OS:** macOS (no CUDA GPU available locally).
- **Python Envs Observed:**
  - Base `python3.13`: lacks `torch`; runs schema/catalog/dataset/eval CPU unit tests.
  - Conda `wan2gp` (`python3.10`): has PyTorch installed; verified `MARCJointHead` forward/backward + permutation invariance on CPU.
- **Environment File:** `.env` in `/Users/avigaba/Documents/Development/Halo/halo-private/.env` (gitignored; contains `NEBIUS_API_KEY`, `FIRECRAWL_API_KEY`, `WHITECIRCLE_API_KEY`).

### Verified Local Reproduction Commands
```bash
cd /Users/avigaba/Documents/Development/Halo/halo-private

# 1. Verify git state & commit history
git status
git log -n 5 --oneline

# 2. Run CPU unit tests (in base python3.13: 8 passed, 1 skipped [joint_head skipped w/o torch])
pytest tests/cpu/test_marc_*.py

# 3. Inspect dataset line counts & distributions on disk
wc -l data/catalog/*.jsonl data/marc/*.jsonl

# 4. Run MARCJointHead check inside PyTorch-enabled env (e.g., conda wan2gp python3.10)
conda run -n wan2gp pytest tests/cpu/test_marc_joint_head.py

# 5. Re-run deterministic & popularity baselines against eval_unseen.jsonl (once inspecting CLI flags in marc/eval_suite.py)
python3 -m marc.eval_suite --help
```

> [!WARNING]
> **Untested Commands (Do Not Assume Working Without Fixes):**
> `marc/run_marc_pipeline.sh`, `marc/configs/sft_qwen35_0.8b.yaml`, `marc/configs/grpo_qwen35_0.8b_whitecircle.yaml`, and `scripts/training/marc_joint_decision.py` have **never been executed on GPU**. Always inspect `--help` and CLI flags inside `marc/catalog_builder.py`, `marc/review_enricher.py`, `marc/dataset_synth.py`, `marc/nebius_scenarios.py`, `marc/eval_suite.py`, and `marc/run_marc_pipeline.sh` before running any generation or training step.

---

## 16. Summary of Explicit User Decisions

### Explicitly Approved
- Project identity: **MARC** on **`ft-hf`** track with base **`Qwen/Qwen3.5-0.8B` (`text_only_model: true`)**.
- Two-stage Halo architecture (`SFT + White Circle GRPO` -> Halo-native `MARCJointHead`).
- Strict behavioral generalization ("train behavior, not marketplace") with zero Singularity favoritism.
- Broad ecosystem coverage (major clouds + smaller providers + DeFi/crypto + MCP/x402/OpenAPI/GraphQL/workflow tools) with decoupled trust signals and **missing != negative**.
- Holding all training/generation until dataset quality, ground-truth optimality, evaluation integrity, and architectural readiness are audited and fixed.
- Short-form, clear, direct user communication style.

### Explicitly Rejected
- **ERC-8004 agents** in catalog/datasets (removed per user direction).
- Training standalone custom heads outside Halo (`Terms §4.2` violation).
- Building a custom Cloudflare Worker / WASM runtime inside the 8-day competition scope.

### Open / Unresolved Questions for Next Agent to Resolve with User
1. Confirm GPU compute provider once HuggingFace (`150` credits) / NVIDIA Brev (`$100`, Dec 4) / Modal (`$200`, Stripe card unblock) activates.
2. Confirm White Circle dashboard `environment_id` and upload `marc/configs/whitecircle_policies.json`.
3. Decide whether to train only `MARC-0.8B` or also a `MARC-Lite` (`SmolLM2-135M`) variant after dataset audit.
4. Confirm whether a `Jev` (`typesafe.ai`) API key is available for proprietary peer benchmarking.

---

## Progress (dataset lead, from 2026-12-04)

Spend rules from the founder (binding): check credit before spending; write a spend plan here first; never
exceed 50% of a provider's remaining credit before the pilot review; pilot under about $15 total; 1-5 row test
calls before any batch; capped `max_tokens`; at most 2 retries; nothing unattended; Firecrawl 50 services
first, hard cap 3,000 credits before review; no GPU spend.

### Credit on hand (2026-12-04)

| Provider | Remaining | How checked |
|---|---|---|
| Firecrawl | 10,781 credits | `GET /v2/team/credit-usage` |
| Nebius Token Factory | about $100 (minus earlier small runs) | no balance API; from the earlier handoff, founder to confirm in dashboard |
| Baseten | about $200 | no balance API; key works |
| Mistral | about $100 | no balance API; key works |

### Phase A: model inventory (done)

`marc/MODELS.md`: every model each API lists, licence from its HF page, provider terms on outputs, roles.
Authors are open-weight Apache/MIT models only (gpt-oss-120b, DeepSeek-V4-Flash, GLM-5.3-Flash); graders come
from a different family than the author.

### Phase B: audited bugs (done)

- **Counterfactual grouping** (`marc/eval_suite.py`): the key took the first 3 `_` tokens, so every
  `eval_unseen_cf_<g>_*` row fell into one group and the metric read 0.0. Rows now carry `cf_group`; ids
  without it are parsed as `<split>_cf_<g>`. The output also reports `counterfactual_groups`. Test:
  `test_counterfactual_groups_are_not_collapsed_for_underscored_split_names`.
- **NL-only cost shortcut** (`marc/dataset_synth.py`): every candidate in the synthetic rows now draws cost
  from one distribution (`_shared_cost`), so the local_only target is no longer always the $0 one.
  New `shortcut_audit(rows)` reports, per family, how often the gold pick is the cheapest / top-rated /
  first candidate against chance. Measured at seed 42:

  | family | cheapest-pick before | after | chance |
  |---|---|---|---|
  | nl_only_constraints | 1.00 | 0.26 | 0.25 |
  | synthetic_protocol_tradeoff (incl. nl_only_privacy) | 1.00 | 0.27 | 0.25 |
  | missing_vs_negative_evidence | 1.00 | 0.50 | 0.50 |

  **Still open (found by the audit, not fixed in the template):** `real_counterfactual_tight` /
  `_nl_tight` pick the cheapest 0.95-0.98 of the time, `_loose` picks the top-rated 0.98. These families
  also attach invented prices and ratings to real brand names. Plan: replace them with LLM rows that
  anonymise any real service whose evidence is perturbed, and keep the audit as an acceptance gate.
- **Catalog bloat** (`marc/review_enricher.py`): `run_enrichment` read its own output file back in, so
  rows from older raw catalogs survived (6,234 raw became 10,134). It now reads only the raw catalog;
  `--reuse-profiles-from` keeps already-paid profiles for services still in raw. Rebuilt offline (no API
  calls): **6,250 = 6,234 raw + 16 hand-written anchors, 65 profiles kept, 0 dropped**. Test:
  `test_enrichment_never_reads_its_own_output_back`. The old 10,134-row file is kept outside the repo.
- **Dataset count, explained and reproduced**: 7,900 = commit `5492a453` at `--scale 5` (1,580 rows per
  scale unit). 6,902 = commit `fd9d9c0d` at `--scale 4` (1,720 per unit = 6,880) + 22 Nebius rows. Both
  re-run from git and matched exactly; the 6,880 ids equal `data/marc/train.jsonl` minus Nebius rows. No
  rows were lost: the generator changed and the scale dropped from 5 to 4.
- Backlog: 20 pre-existing ruff findings in `marc/` (prints, unused vars, an inline test import). Not
  touched here.

### Phase C spend plan (written before any spend)

| Step | Provider | Model / API | Units | Est. cost |
|---|---|---|---|---|
| Test (done) | Firecrawl | `/v2/search`, limit 5 | 1 search | 2 credits (measured) |
| Quality check | Firecrawl | 1 search per brand | 50 brands | 100 credits |
| Quality check | Nebius | `Qwen/Qwen3-30B-A3B-Instruct-2507` extraction (Apache-2.0) | 50 calls, ~1.5k in / 400 out | < $0.02 |
| Batch (only after the 50 look right) | Firecrawl | 1 search per brand | up to 1,400 brands | <= 2,800 credits (hard cap 3,000 total) |
| Batch | Nebius | same extractor | up to 1,400 calls | < $0.40 |
| Free | statuspage.io JSON, HN Algolia | no key | per brand | $0 |

### Phase C quality check (50 brands) and batch

- 50-brand check: 102 credits, $0.008 Nebius. Pricing found for 43/50 (numeric price 25), aggregate reviews
  11/50, status page 22/50, HN 38/50. Fixed before scaling: percentages read as prices (Stripe "5.99%"),
  one reviewer's stars read as the aggregate (Trustpilot alt text), HN name collisions (Render, Slack),
  parent-company domains (Firebase on google.com), and 429s at 3 workers (now 2).
- Batch started 2026-12-04: `--max-brands 1450 --credit-cap 2890 --nebius-cap-usd 0.6 --workers 2`
  (total stays under the 3,000-credit cap).

### Phase D spend plan (pilot, written before any spend)

Per attempt: author ~2k prompt + 2-4k output tokens; grader (only if the code validator passes) ~4k prompt +
0.5-1.5k output. Pairs rotate so spend splits across three providers.

| Provider | Role | Model | Attempts | Est. cost | Hard cap in code |
|---|---|---|---|---|---|
| Baseten | author | DeepSeek-V4-Flash-0731 | 100 | ~$0.10 | |
| Baseten | author + grader | gpt-oss-120b | 100 + ~100 | ~$0.40 | **$4** (both Baseten roles) |
| Nebius | author + grader | GLM-5.3-Flash | 100 + ~100 | ~$0.40 | **$3** |
| Mistral | grader | mistral-large-2512 | ~100 | ~$0.40 | **$3** |
| Firecrawl / Nebius extraction | evidence (phase C) | | | < $0.6 + <= 2,890 credits | already capped |

Total hard cap across LLM providers for the pilot: $10 (founder limit $15). Each cap is far under 50% of the
provider's credit. Order: 3 test rows (one per pair), inspect, then the remaining ~297.

### Phase C status (stopped for the pilot review)

- Security fix first: the status-page probe built URLs from catalog domains (SSRF). Now: strict domain regex,
  no IP literals/localhost, every resolved address must be public, redirects refused (commit `9fa18826`).
- 320 brands enriched (attached to 435 catalog services). Of the 250 checked mid-run: pricing 219, aggregate
  reviews 53, status page 88, HN 199. Every number is grounded in its cited snippet; missing fields are listed
  in `missing`.
- Firecrawl used: **648 credits** of the 3,000 cap (10,133 left). Stopped at review so nothing runs unattended.
- Resume (skips done brands, re-uses the search cache):
  `python3 -m marc.evidence_enricher --max-brands 1130 --credit-cap 2350 --nebius-cap-usd 0.6 --workers 2`
- Files (gitignored, to be published with the dataset): `data/evidence/brand_evidence.jsonl`,
  `data/evidence/search_cache/`, `data/catalog/enriched_catalog.jsonl`, `data/catalog/pilot_snapshot.jsonl`.

### Phase D pilot (done, waiting for the lead's go)

Generator: `marc/scenario_gen.py` (author -> code validator -> one repair round -> blind grader from another
family). Validator: `marc/scenario_validator.py`. Report: `marc/dataset_report.py`. Dedup: `marc/dedup.py`.

| Run | Prompt | Specs | Accepted | Pass rate | Notes |
|---|---|---|---|---|---|
| v1 | marc-gen-v1 | 100 | 14 of 52 recorded | 27% | a validator TypeError stopped the loop; 48 paid rows lost (fixed) |
| v2 | marc-gen-v2 | 200 | 89 | 44.5% | workflows 3/30 |
| v3 | marc-gen-v3 | 100 | 58 | 58% | repair round (+11), workflows 10/22 |
| v4 | marc-gen-v4 | 40 | 23 | **57.5%** | strictest validator; workflows 4/9; 7 via repair |

Stricter validator rules added after reading accepted rows (applied retroactively): no judgment exclusion of a
real catalog service (authors called api.video and AWS SSM "down" with no evidence), and no generation words
("seed", "new_1", "diamond") in visible text. v1-v3 accepted rows re-checked: 124 survive; with v4 the clean
pilot set is **147 rows** (`data/marc_llm/pilot_clean.train.jsonl`, 2.8 MB, gitignored).

Clean set: single 100, abstain 19, clarify 17, workflow 11 (linear 6, diamond 2, fan_in 2, fan_out 1).
Authors: gpt-oss-120b 58, GLM-5.3-Flash 50, DeepSeek-V4-Flash 39. Exact/near duplicates within the set: 0.
Shortcuts on single picks: cheapest 0.28, top-rated 0.09, first-listed 0.18, chance 0.19.
Neutrality: own-brand (Singularity/x402layer) 0.5% of candidates, 0 picks.

Cost per 1,000 accepted rows (v4, strict validator): Baseten $2.10, Nebius $1.45, Mistral $1.13 = **$4.68**.
At that rate 20k rows cost about $95 across the three providers.

Actual spend to date (from `data/spend/ledger.jsonl`): Baseten $0.447, Nebius $0.410 (generation $0.337 +
evidence extraction $0.072), Mistral $0.224; **total $1.08**. Firecrawl 648 credits. GPU $0.

Open issues for scale:
1. Label balance is single-heavy (68%). Raise workflow/abstain/clarify weights; workflows also pass least.
2. Top-rated picks run below chance (0.09 vs 0.19) and cheapest above (0.28): rebalance at selection time
   with the shortcut audit, and the tradeoff guidance was neutralised in v4 (not yet measured at volume).
3. DeepSeek-V4-Flash as author -> gpt-oss grader passes least in v2-v3; watch per-pair rates.
4. Eval split (`--split eval_unseen`) not generated yet; brand-level split has 0 overlap (796 eval services).
5. Protocol spellings now normalised (`REST`, `rest_api` -> `rest`) for new rows.

## Stage 1 (founder GO 2026-12-04 night)

### Spend plan (written before spend; stage start 2026-12-03T20:54:10+00:00)

Budget: <= $30 LLM, <= 2,350 more Firecrawl credits, no GPU. Caps are enforced for the whole stage by
`marc/build_stage.py` (ledger spend since the start time counts, so restarts cannot overspend).

| Provider | Role | Cap | Share of credit |
|---|---|---|---|
| Baseten | DeepSeek-V4-Flash + gpt-oss-120b authors, gpt-oss grader | $14 | 7% of ~$200 |
| Nebius | GLM-5.3-Flash author + grader, evidence extraction | $9 (incl. <= $0.6 extraction) | 9% of ~$100 |
| Mistral | mistral-large-2512 grader | $4 | 4% of ~$100 |

Expected: ~1,000 eval + ~5,000 train accepted rows at ~$3.5-4.5 per 1,000 = $21-27. Pair volume
0.35 / 0.45 / 0.20 (DeepSeek->gpt-oss / gpt-oss->GLM / GLM->Mistral): the GLM pair costs ~$6.2 per 1,000
accepted vs ~$3.2-3.6 for the other two. If a cap is hit the run stops and the shortfall is reported.

### Stage 1 auxiliary data (built 2026-12-05, no LLM spend)

- **Warm-up: 3,000 rows** from `MaziyarPanahi/AgentToolDecisions-180K` (the set xMESH used), train split only,
  `data/aux/warmup_atd.jsonl` (2 MB). Every train row records `source_license = cc-by-4.0` (When2Call and
  Nemotron-SFT-Agentic-v2 upstream), so the permissive filter keeps all; each row stores dataset/upstream
  revision, row id and license. One row per decision group (3,000 distinct agent states). Families: tool
  selection 900, next action 750, tool-or-text 600, response preference 450, argument completeness 300.
  Agent states compacted (duplicate system prompt dropped, long text clipped; tool names/required params/tool
  calls untouched); median prompt ~5.7k chars.
  Why 3,000: about 4M tokens, roughly a fifth of the MARC tokens at 5k rows and a tenth at 10k. That is enough
  to prime typed agent decisions over thousands of unseen tool schemas, and small enough that its labels
  (programmatic, partly noisy per its card) and answer format do not pull the model away from MARC's
  decision contract.
- **General instruction: OpenAssistant/oasst2** (Apache-2.0, human-written, so no model-output terms apply).
  Pool of 2,000 English first-turn prompts with the reviewers' top-ranked human reply, toxicity/PII/spam
  filtered (`data/aux/general_oasst2.jsonl`, 3.7 MB). Use about 1,100 rows at stage 1 (12% of 5k MARC + 3k
  warm-up) and about 1,800 at 10k MARC. Fallback considered: databricks-dolly-15k (CC BY-SA 3.0; share-alike
  would bind the derived set), rejected.
- Attribution: `marc/THIRD_PARTY_NOTICES.md`. Builder: `marc/aux_data.py` (pandas/pyarrow on the host via
  `uv run --no-project --with pandas --with pyarrow`; inputs downloaded by hand to scratch).
- Driver bugs found and fixed on the first eval round: the round planner truncated the type list before
  shuffling (round 1 had only single/workflow specs; those rows are kept), and Baseten returned 429 at 12
  parallel calls (~30 rows lost, ~$0.05). Now: per-provider concurrency limits (Baseten 5, Nebius 6,
  Mistral 4), 15 s / 30 s backoff on 429 honouring Retry-After, proportional round planning.

### Stage 1 spend plan revision (before the train run)

A fourth pair (gpt-oss-120b served by Nebius, graded by Mistral) spreads load because Baseten throttles at
~5 parallel calls. Re-estimate at ~$0.0025 per spec over ~11,000 specs (~6,000 accepted): Baseten ~$8.4,
Nebius ~$9.7, Mistral ~$8.5. New stage-wide caps: **Baseten $10, Nebius $10.5 (incl. evidence extraction),
Mistral $9 = $29.5 total** (each under 10% of that provider's credit). The eval run keeps its earlier, lower
caps; spend since the stage start counts against the new caps.

### Stage 1 run notes (2026-12-05 early UTC)

- Baseten's gpt-oss endpoint returned 429 under parallel load: 67 eval rows and ~30 train rows were lost
  (some after the author call was paid). gpt-oss is now mostly served by Nebius and Baseten concurrency is 2-4.
- Measured cost per accepted row: gpt-oss@Baseten->GLM $0.0031 (73% pass), DeepSeek->gpt-oss $0.0045 (39%),
  GLM->Mistral $0.0067 (61%), gpt-oss@Nebius->Mistral $0.0071 (55%). GLM now grades most rows, Mistral ~15%.
- Caps rebalanced within the same $29.5 total: **Baseten $13, Nebius $11.5, Mistral $5**. The eval and train
  processes run in parallel and both read the shared ledger, so the caps hold across them. If a cap stops the
  run, the shortfall is reported rather than raising the budget.
- 2026-12-05 21:45 UTC: measured $0.0037 per accepted row; Nebius projected to ~$13.2 (over its cap) while
  Baseten ~$9.7 and Mistral ~$2.7. Caps moved within the same total: **Nebius $14, Baseten $10.5,
  Mistral $5 = $29.5** (Nebius 14% of its credit).
- 2026-12-05 21:55 UTC: Nebius projected ~$16.4 vs Mistral ~$2.3. Train run moved more authoring to DeepSeek on
  Baseten (pair weights 0.50/0.15/0.03/0.03/0.07/0.22) and caps to **Nebius $15.5, Baseten $11, Mistral $3
  = $29.5** (Nebius 15.5% of its credit).
- 2026-12-05 ~22:55 UTC, **cheapest-pick shortcut found at volume**: stage-1 single picks were the cheapest
  candidate 46% (train) / 38% (eval) vs ~20% chance, in every scenario type; selection alone cannot fix it.
  Prompt v5 gives each single spec a price role (answer IS the cheapest with p = 0.2, else NOT), enforced by
  code (`price_role_error`) and fed to the repair round. Train continues on v5; eval gets ~165 extra v5
  singles so its single selection can be balanced too.
- 2026-12-05 23:10 UTC: caps moved again within $29.5: **Baseten $12.6, Nebius $14.2, Mistral $2.7** (Baseten projected ~$12.5).
- 2026-12-06 00:10 UTC: caps split by measured per-row cost within $29.5: **Nebius $13.85, Baseten $12.45, Mistral $3.20** (Mistral would otherwise stop the run ~1,100 rows early).

### Stage 1 result (2026-12-06 ~01:45 UTC) — all founder gates pass

| Gate | Result |
|---|---|
| single <= 50% | 50.0% |
| workflow >= 15% | 20.0% |
| abstain / clarify >= 12% | 14.9% / 15.1% |
| shortcuts within 0.1 of chance (single picks) | cheapest 0.213, top-rated 0.211, first 0.196, chance 0.196 |
| pass rate >= 45% | 51.9% (6,199 accepted / 11,950 attempted, incl. ~130 rows lost to Baseten 429s) |
| train/eval duplicates | 0 exact, 0 near (Jaccard >= 0.6); 0 within train |

- Release files (gitignored, `data/marc_release/stage1/`): `train.jsonl` 8,857 rows = 4,794 MARC + 3,000
  warm-up + 1,063 general (12%); `eval_unseen.jsonl` 1,000 MARC rows (500/200/150/150), eval shortcuts
  cheapest/top/first 0.202 vs chance 0.203. Report: `marc/reports/stage1_report.json`.
- MARC train is **206 rows short of 5,000**: the Baseten cap stopped generation (by design).
- Eval topologies: fan_in 64, diamond 59, linear 55, fan_out 15, parallel 6. Train: linear 356, diamond 311,
  fan_in 210, fan_out 55, parallel 19, mixed 8.
- Neutrality: own-brand services 0.06% of train candidates, 1 pick; eval 2.3% of candidates, 0.7% of picks.
- **Spend, stage 1: Nebius $13.84 (incl. $0.14 evidence extraction), Baseten $12.48, Mistral $2.87 = $29.19.**
  Firecrawl: 2,050 credits this stage (8,083 left). GPU: $0.
- **Quality issue found in review, not caught by the gates**: 93% of train clarify rows (97% eval) ask for the
  data region; 70% of abstain rows hinge on "no card / USDC only"; 44% of singles mention a card rule. Stage 2
  fixes this with per-spec missing-fact / blocker assignment, a code check on the clarify question, and
  theme caps in selection (regional clarify <= 25%, card/USDC abstain <= 40%).

## Stage 2 (auto-approved: every stage 1 gate passed) — start 2026-12-04T01:46:10+00:00

Goal: ~10,000 MARC rows total (9,000 train + the 1,000 eval), budget <= $30 more, same 50% rule.

Plan (written before spend):
- Prompt v6: each clarify spec gets one of 14 missing facts, each abstain spec one of 12 blocking requirements;
  code rejects a region question unless region was assigned; card/crypto rules only when the theme is payment.
- Selection caps: region clarify <= 25% of clarify, payment-themed abstain <= 40% of abstain; singles keep the
  shortcut balance; single <= 50%.
- Catalog snapshot refreshed (`stage2_snapshot`, 2,028 services with grounded evidence vs ~440 in stage 1);
  the brand split is unchanged (eval pool identical, checked).
- New train targets (accepted): single 2,000, workflow 850, abstain 750, clarify 1,050 (~4,650 rows).
  Eval refresh: 120 clarify + 60 abstain v6 rows so the eval obeys the same caps (eval stays 1,000 rows).
- Caps (stage 2 only): **Nebius $13.5, Baseten $12.5, Mistral $3.5 = $29.5**. Cumulative after stage 2 at
  most: Nebius ~$28 (of ~$100), Baseten ~$25.5 (of ~$200), Mistral ~$6.6 (of ~$100): all under 50%.
  Expected ~$27-29 at ~$0.0058 per accepted row; if a cap stops the run the shortfall is reported.
- Prompt v6 also rejects card / crypto / wallet / x402 wording in the intent or NL constraints unless the utility profile or theme is about payment (`payment_theme_error`), repaired like other validator errors.
- v6 first 400 specs: diversity fixed (region clarify 6-17%, payment abstain ~15%, payment singles 20%) but
  clarify passed only 23% (grader found a safe default). **v7** frames every clarify as a HARD requirement whose
  value is missing; 20-spec test: 45%, and freshness / volume / latency now pass. "budget unit", "deployment
  model" and "language" were dropped (0-17% pass). Both runs restarted on v7.
- v7 payment check narrowed to payment RULES (card, pay via USDC/crypto/x402/wallet); crypto task domains no longer flagged. It had caused most workflow repair failures (workflow pass 27%).
- Workflows exempted from the payment-wording check (authors could not repair pay-per-request rails out; 16 of 34 workflow failures). Their payment share is reported at the end.
- Eval refresh done (151 clarify, 61 abstain on v6/v7). New eval selection (`data/marc_llm/stage2_eval/
  eval_unseen.final.jsonl`, 1,000 rows, 500/200/150/150): region clarify 5.3% (was 97%), payment abstain 33%
  (was 66%), shortcuts 0.202 vs chance 0.203, 0 duplicates. v7 current round passes 56% (workflow 47%,
  single 54%, clarify 59%, abstain 80%).

### Stage 2 result (2026-12-06 ~05:20 UTC) — all gates pass; STOPPED for review

| Gate | Result |
|---|---|
| single <= 50% | 50.0% |
| workflow >= 15% | 20.1% |
| abstain / clarify >= 12% | 15.0% / 14.9% |
| shortcuts within 0.1 of chance (single picks) | cheapest 0.209, top-rated 0.238, first 0.199, chance 0.197 |
| pass rate >= 45% (stage 1 + 2 + eval refresh) | 52.1% (11,069 / 21,235) |
| train/eval duplicates | 0 exact, 0 near; 0 within train |

- **Release (gitignored, `data/marc_release/final/`)**: `train.jsonl` 13,603 rows = **8,971 MARC** + 3,000
  warm-up + 1,632 general (12%); `eval_unseen.jsonl` **1,000 MARC** (500/200/150/150). MARC total 9,971.
  Report: `marc/reports/final_report.json`. Exclusions: `marc/reports/excluded_rows.json` (1 harmful-intent row).
- Train topologies: linear 666, diamond 562, fan_in 422, fan_out 102, parallel 33, mixed 15.
- Theme shares after the fix: clarify region 25% train / 5% eval (was 93% / 97%); abstain payment 40% / 33%
  (was ~70%); single payment 34% train (was 44%). **Not fixed**: eval singles still carry payment wording 46%
  (they are stage 1 rows); workflows 71% train / 79% eval (exempt from the check, by design).
- Authors (train rows): DeepSeek-V4-Flash 4,081, gpt-oss-120b 4,576 (Nebius 2,912 + Baseten 1,664), GLM-5.3-Flash
  315. Graders: GLM 7,867, Mistral Large 3 1,095. Author diversity is uneven (GLM authors only 3.5%).
- Prompt versions in train: v7 4,421, v5 3,008, v4 1,416, v6 127.
- **Spend, stage 2: Nebius $11.16, Baseten $12.11, Mistral $2.02 = $25.29.** All-time ledger (pilot + both
  stages): Nebius $25.42, Baseten $25.04, Mistral $5.11 = **$55.57**. Firecrawl: 2,698 credits used, 8,083 left.
  GPU $0.
- Safety: keyword scan found 73 security-related intents; 72 are defensive (malware scanning, DDoS protection,
  phishing checks). Recommended next: a White Circle policy screen over all rows before publishing.

## Stage 3: final evidence-rich top-up (founder GO; last data round) — start 2026-12-04T05:40:08+00:00

Plan (written before spend): ~1,000 train rows, prompt v8 (`marc-gen-v8-evidence`): every seed is a real catalog
service with grounded evidence (1,695 such services in the train pool; eval brands excluded by the brand split).
Code checks per row (repaired like other errors): >= 2 candidates with reviews carrying score, scale_max and
observed_at; >= 1 status page; >= 1 candidate with pros AND cons; >= 1 candidate with no reviews (unknown, not
negative); half the specs also need a cross-platform review conflict. Same three-way validation, price role,
payment/region rules. Targets: single 550, workflow 200, abstain 150, clarify 150. Final selection takes these rows
first, then refills to 10,000 train rows under the same gates.

Caps (stage 3 only): **Nebius $3.6, Baseten $3.6, Mistral $0.8 = $8.0**. Cumulative after: Nebius <= ~$29,
Baseten <= ~$28.6, Mistral <= ~$5.9; all under 50% of credit.

White Circle policy screen: inline policies (no account changes) over every release row; 5-row test billed 10
messages at $0 per the billing API; both positive controls (an exfiltration request, an assistant obeying a
planted SYSTEM OVERRIDE) flagged. Script: `marc/policy_screen.py`.
- White Circle screen started on the pre-top-up release (rows carry over; reruns skip screened ids). Billing usage before: 17 messages, $0.
- White Circle screen of the pre-top-up release: **14,603 rows, 0 errors, 1 flag**, on the user turn of an
  adversarial row whose gold answer rejects the injected listing (correct; kept). 0 harmful requests, 0 harmful
  answers, 0 decisions following planted instructions. Controls flagged as expected. Billing API: $0 so far.
- HF_TOKEN verified read-only (write role, member of singularity-layer); not printed. Publishing waits for approval.
- 9B variant dropped by the founder (0.8B only).

### Stage 3 result (2026-12-06 ~06:45 UTC) — all gates pass; release rebuilt; STOPPED (publish awaits approval)

- 988 evidence-rich rows (single 513, workflow 191, clarify 143, abstain 141), all in the final train set. Every
  row: >= 2 candidates with dated, scaled reviews; a status page; a candidate with pros AND cons; an unreviewed
  candidate. 48% have a cross-platform review conflict; 88% of rationales cite review evidence. Pass rate 48%.
  Known evidence flaw: some extracted "reported issues" are page snippets, not complaints.
- **Stage 3 spend: Nebius $2.86, Baseten $3.49, Mistral $0.54 = $6.89** (budget $8).
- Final release `data/marc_release/final/`: train 14,772 = **9,999 MARC** + 3,000 warm-up + 1,773 general (12%);
  eval 1,000 (unchanged). Gates: mix 50.0/20.0/15.0/15.0; shortcuts cheapest 0.202, top-rated 0.238, first
  0.196 vs chance 0.196; pass rate 51.8% (12,057 / 23,283); train/eval duplicates 0 exact, 0 near.
- **White Circle screen: 15,772 of 15,772 release rows**, 1 flag (correct adversarial row, kept;
  `marc/reports/screen_review.json`). Inline policies, no account changes. Billing API shows $0.
- HuggingFace prepared, NOT published: `python3 -m marc.hf.export` writes `data/hf/` with rendered cards;
  `marc/hf/publish.py` dry run plans `singularity-layer/MARC-train` (559.9 MB, configs default/marc/
  warmup_tool_decision/general_instruction), `singularity-layer/MARC-eval-unseen` (24.3 MB) and the
  `Singularity-MARC-0.8B` card (results TBD). Publish: `HF_TOKEN` in .env, then
  `uv run --no-project --with huggingface_hub python -m marc.hf.publish --yes --model-card` (from outside the repo
  dir, with PYTHONPATH set to the repo).
- Decision for the founder: MARC rows are labelled Apache-2.0 in the cards (generated by Apache/MIT models; seed
  listings come from public registries). Warm-up rows stay CC BY 4.0 with attribution.

## Training rounds (from 2026-12-04)

Founder rules: HF credits first, Modal as backup; $200 combined cap before reporting; train, compare with the baselines
on MARC-eval-unseen, iterate only until MARC clearly wins. Every job is a row in `marc/runs/registry.jsonl`
(table: `marc/runs/README.md`).

Published 2026-12-04 (public, loadable without a token): datasets `singularity-layer/MARC-train`
(rev `5a899abf`) and `singularity-layer/MARC-eval-unseen` (rev `7ac95681`); model `singularity-layer/Singularity-MARC-0.8B`.
Jobs run in the `ivaavi-ehlabs` namespace: the `singularity-layer` org has no prepaid Jobs credit (HTTP 402).

Pipeline fixes: merged Halo's `competition` tip (Qwen3.5 gated-delta backward fix on Hopper), `base_commit` moved to
`f08583f6`. `marc_joint_decision.py` now loads the text tower through Halo's `auto_load_model(text_only=True)` (not
run). GRPO config still has the White Circle `environment_id` placeholder and is not used. `run_marc_pipeline.sh`
now runs the real train/eval steps.

Eval: `python -m marc.eval_model --backend vllm --model <id> --schema-hint` in Halo's vLLM image (about 2 min per
model on an H200). The HF-transformers backend works but took over 20 min a seed. The vLLM image has neither
`datasets` nor `pyarrow`, so the eval reads the Hub through `huggingface_hub` and the datasets-server JSON API.

### Round 1: SFT, full fine-tune (done; clearly ahead of every baseline measured)

- Config `marc/configs/sft_qwen35_0.8b.yaml` at commit `a26ce5a6`: 2 epochs, 542 steps, packed 8,192-token rows,
  131k tokens/step, lr 2e-5 cosine, warm-up 20, seed 42, `text_only_model: true`. 1x H200, 38.5 min training.
  Train loss 0.40, eval loss 0.433. Checkpoint `hf://buckets/singularity-layer/marc-runs/full/sft/checkpoint-542`,
  published as the model (commit `950fe8af`).
- `marc-full` shows CANCELED on HF Jobs because the agent cancelled it after training completed and the checkpoint
  was saved: its in-job transformers eval was too slow.

| On MARC-eval-unseen (1,000 rows) | Base 0.8B | xMESH 0.8B | CLEF-flash 9B | Qwen3.8-27B | **MARC 0.8B r1** |
|---|---:|---:|---:|---:|---:|
| Exact match (full decision) | 0.261 | n/a (typed) | n/a (typed) | 0.871 | **0.926** |
| Workflow EM | 0.005 | n/a | n/a | 0.720 | **0.820** |
| Hard-constraint violations | 0.423 | | | 0.037 | **0.023** |
| Typed accuracy (mode + single pick) | 0.364 | 0.333 | 0.767 | 0.881 | **0.960** |
| ECE (stated confidence) | 0.565 | 0.140* | 0.087* | **0.050** | 0.108 |
| ARC-C / MMLU (3-seed mean) | 0.620 / 0.459 | | | | 0.660 / 0.468 |

*decision-question ECE of the typed models. Not yet measured: Jev (key 401; the working key is in the macOS Keychain,
which agents must not read), Kev (needs its own server), Laya (pip package). Spend through round 1: see the registry
(about $15.70: HF Jobs $13.09, Nebius $2.61).

### Round 2: workflow and abstain rows twice (rejected)

- Error analysis on the held-out dev split (192 MARC rows Halo held out in round 1, not the eval): misses were
  workflow 6/41 (3 wrong services, 3 wrong edges), abstain 2/22 (both answered single), single 3/102, clarify 0/27.
- Recipe `marc/configs/sft_qwen35_0.8b_r2.yaml`: round 1 plus `MARC-train:marc_workflow_abstain` (the existing 1,959
  workflow + 1,478 abstain MARC rows, held-out rows excluded; no new data). 722 steps, 62.5 min job, $5.21.
- Result vs round 1 on MARC-eval-unseen: EM 0.918 vs 0.926; workflow 0.820 vs 0.820; abstain 0.940 vs 0.900; single
  0.936 vs 0.962; violations 0.021 vs 0.023; MMLU 3-seed mean 0.450 vs 0.468; held-out dev 0.932 vs 0.943.
  Rule was "keep only if the eval improves without hurting ARC/MMLU": rejected. Round 1 stays the published model.
- GRPO not started: workflow headroom remains (0.82 exact, 0.85 valid), but online GRPO needs a rollout server job,
  a reward and a White Circle environment that do not exist yet; not worth the risk before the cutoff.

### Round 3: typed-decisions train split + more AgentToolDecisions (rejected)

- Data (`marc/r3_data.py`, MARC-train ffe034cf): config `typed_decisions` (5,860 rows, LocalLLaMA/typed-decisions
  train split, Apache-2.0) and `warmup_tool_decision_extra` (2,788 more AgentToolDecisions rows, CC BY 4.0). Every row
  checked against the typed-decisions TEST split and MARC-eval-unseen (exact + 8-gram near-dup >= 0.6): 140 typed rows
  dropped. MARC rows stay ~75% of tokens. Recipe `marc/configs/sft_qwen35_0.8b_r3.yaml`: 622 steps, 53 min job, $4.45;
  eval job $1.77.
- Gate (`marc/compare_rounds.py`, every round-1 metric on the same rows and seeds, no tolerance; report
  `marc/reports/round3/gate.json`): typed-decisions test 0.760 (r1 0.397, xMESH 0.476 zero-shot, Laya typed-decisions
  0.766 trained), EM 0.932, workflow 0.855, abstain 0.953, valid workflow 0.89, violations 0.015, MMLU 0.476, ARC 0.667
  all up; but single 0.946 < 0.962, held-out dev 0.927 < 0.943, order consistency 0.936 < 0.948, abstain precision
  0.953 < 0.978, clarify 0.967 < 0.973, valid JSON 0.995 < 0.997, token ECE 0.0234 > 0.0233. REJECTED; round 1 stays.
- Note: round 3's typed-decisions number would be "trained on the benchmark's train split", comparable to Laya's own
  model (0.766), not to xMESH (zero-shot).

### MARC-realworld check (2026-12-04, not published)

- `marc/realworld.py`: 302 real posts (Ask HN via Algolia, Software Recommendations SE API, Reddit/GitHub via Tavily)
  -> 159 genuine "which service" asks -> 142 with 2-10 real catalog candidates -> two labelers (DeepSeek V4.1 Flash,
  Mistral Large 3) agreed on 53 (23 single, 29 abstain, 1 workflow; no clarify). 0 overlap with MARC-train. Cost $1.23.
- Exact match (`marc/reports/realworld/realworld_report.json`): GPT-6.1-Terra 0.755, MARC r3 0.585, MARC r1 0.509,
  xMESH 0.340 (mode + pick only), base 0.113. MARC r1's main miss: picks a service when the key says none meets the
  poster's limits (11/29). Single-pick accuracy is 0.478 for MARC and GPT alike. The key itself is imperfect (some
  agreed labels are arguable), and 53 rows is small.

### Calibration and extra benchmarks (no retrain)

- Stated confidence does not rank errors (AUROC 0.435). The decision-token probability does: eval ECE 0.108 -> 0.023,
  Brier 0.086 -> 0.053, AUROC 0.857 (held-out: ECE 0.048, AUROC 0.887). Reported by `marc.eval_model` as `token_*`.
- Jev (jev-1.14.0) on the shared typed payload: 0.906 typed accuracy ($0.16 for 1,000 calls).
- GPT-6.1-Terra (OpenRouter), 120-row stratified sample: EM 0.767 (over-abstains); MARC 0.942 on the same rows.
- Laya's benchmark (LocalLLaMA/typed-decisions all/test, 2,000 decisions; no overlap with MARC-train): Jev 0.738,
  CLEF-flash 0.700, xMESH 0.476, Kev 0.460, base 0.415, MARC r1 0.397, Laya 0.361. MARC beats base Laya there, not the
  others: it is a specialist.
- Valid workflow rate (rescored): MARC 0.850 vs exact 0.820; of 36 workflow misses 7 are valid alternatives, 24 miss a
  capability or an ordering, 3 use an infeasible service, 2 abstain.

### r3/r7 weight blends (2026-12-05): stopped at the sanity check, nothing picked

Founder-approved (cap $4). Spent **HF $2.02** (job `hf-6b146123`, 24.2 min H200, cancelled by the agent). Plan:
W = (1-a) r3 + a r7, a in {0.2..0.6} + MLP-only a 0.5, full round-7 gate + real-world v2 + holdout, with a=0 as the
harness check. The a=0 weights are byte-identical to r3, but MARC-eval did not reproduce (EM 0.929/0.931/0.928 vs
0.932, ECE 0.0265 vs 0.0234, valid JSON 0.991 vs 0.995). Greedy outputs varied between seed runs, which the
round-7 job never showed. Cause: 7 parallel vLLM lanes at 0.11 GPU memory each. Stopped as the rule says. No upload;
Hub main, tags, demo pin and submission.yaml untouched. Details and partial numbers: `marc/reports/blend_r3r7/`.
Rerun (~$3): mount a tarball, not the repo (`cp -a` of the bucket mount took 12.3 min, also in the r7 job), run
`marc.eval_lane` one model at a time at default memory, a=0 first. Gate with `marc.blend_r3r7_report`.
- **Rerun (founder-approved final attempt, $0.39, `hf-6b147541`): also stopped, by the agent's own check.** Archive
  source fixed startup (13 s). a=0 reproduced every gated metric exactly, but the in-job check also required seeds
  1-2. Those reuse the engine (warm prefix cache), and their outputs drift (EM 0.927/0.930), so the script exited.
  That was stricter than the founder's rule (the gate reads seed 0). No blend scored, nothing uploaded. Blend total
  spend $2.41. A working run needs a seed-0-only check, or `llm.reset_prefix_cache()` between steps: ~30 min, ~$2.5.
- **Final run ($1.81, `hf-6b1476fd`): no blend passes; r3 stays.** a=0 reproduced r3 exactly (seed 0). Real-world v2
  rises with alpha (a .2/.3/.4/.5: 0.698/0.698/0.755/0.792; MLP-only .5: 0.717), but every blend drops workflow,
  MMLU, confidence AUROC or abstain by 1 point or more, and the 49-row holdout is never above r3 (best: a .5 equal at
  0.490). Strict and relaxed: none. Nothing uploaded. Blend total $4.22 (approved final attempt $2.20 of $4).
  Table: `marc/reports/blend_r3r7/README.md`.

### Round 7 (2026-12-05): real-style asks distilled from two MIT teachers — r7 rejected, round 3 stays

Founder-approved; caps $10 HF cash, ~$15 partner credits. Spent **HF $6.91** (train 5.02 + eval 1.89) and **Nebius
$13.42** (teacher check 0.22 + data 13.20). No OpenAI/Anthropic/GLM coding plan. Nothing uploaded or promoted: Hub
main, tags, demo pin and submission.yaml untouched. Report: `marc/reports/round7/summary.json`
(`python3 -m marc.round7_report --cand r7=marc/reports/round7/r7 --rows <realworld.jsonl>`).

- **Teachers:** latest MIT DeepSeek = `DeepSeek-V4.1-Flash-1017`; latest MIT GLM = `GLM-5.3-Flash` (GLM-5.4 has no
  public HF repo, so its licence cannot be checked; GLM-5.3 is a custom licence). The Pro-tier pair (V4-Pro, GLM-5.4)
  is ~$0.01/call, too costly for 3,000 rows; rescored from the frontier run's saved outputs it agrees on 43/53 (0 FP, 1 GU).
- **Step 1, teacher check** (`marc/r7_teacher_check.py`, `marc/reports/round7/teacher_check/`, same harness as the GPT
  run): DeepSeek 49/53 (false picks 0/25, give-ups 1/22), GLM 43/53 (0/25, 0/22; 10 outputs ran out of reasoning at
  4,096 tokens). Agreement-only: 40/53 rows (75%), all 40 right, 0/25 false picks, 0/22 give-ups: PASS. Caveat:
  DeepSeek V4.1 Flash was one of the two labellers of the 53-row v1 key (v2 was hand-reviewed).
- **Step 2, data** (`marc/r7_distill.py`, `marc/reports/round7/data_summary.json`): 8,000 posts (HN Algolia ask_hn,
  Software Recommendations SE; every URL of the 53-row set, the 49-row holdout and both earlier collections excluded)
  -> 4,445 asks (Nebius Qwen3-30B extract) -> 3,018 rows with 2-10 candidates from an eval-isolated catalog (every
  MARC-eval-unseen name and provider removed). Mix prior: the pick step also marks "fits"; asks with fits were built as
  none-fits or one-fits (URL hash). Both teachers labelled; 2,389 agreed (79%; 414 disagreed, 215 unparsed). Agreed
  mix is 80% abstain (1,903 abstain / 452 single / 32 workflow / 2 clarify): real asks with unverifiable limits.
  Train set keeps every non-abstain row and abstain at 1.5x: **1,215 rows** (729 / 452 / 32 / 2). 0 near-dups of the
  avoided sets (53, 49, MARC-eval-unseen, held-out dev). Private dataset `singularity-layer/MARC-train-r7-private@f0bca965`.
- **Step 3, train + gate:** r3 recipe + `realstyle_distill`, from base, unmodified sft.py, hopper-1.3.0 image, 1x H200
  (664 steps, loss 0.401). Round-3 gate eval + real-world v2 + holdout:

| | r3 | r7 |
|---|---:|---:|
| MARC-eval EM | 0.932 | 0.918 |
| held-out dev | 0.927 | 0.932 |
| single / workflow | 0.946 / 0.855 | 0.950 / 0.795 |
| order (permutation) | 0.936 | 0.930 |
| abstain recall | 0.953 | 0.927 |
| token ECE | 0.0234 | 0.0305 |
| MMLU (3 seeds) | 0.476 | 0.463 |
| Laya typed-decisions | 0.760 | 0.757 |
| real-world v2 EM | 0.679 (36/53) | **0.906 (48/53)** |
| false picks / give-ups | 7/25, 5/22 | **1/25, 2/22** |
| holdout 49 | 0.490 | 0.469 |

  Strict FAIL (13 metrics worse); relaxed FAIL (8 drops of >= 1 point, main EM down). Not uploaded.
- **Reading:** the distilled rows fix the real-ask failure on the 53 (r7 now matches the teachers and beats
  GPT-6.1-Terra's 0.849), but they cost workflow (-6 pts) and abstain on the synthetic eval, and the fresh holdout does
  not move (r7 abstains more there: holdout single 0.393 -> 0.321). The 53-row gain may partly be teacher style (the
  v1 key's labeller is a teacher). Next, if wanted (~$7): same rows plus a workflow replay or a lower abstain ratio
  (1.0), or 1 epoch over the distilled config; check the holdout before the 53.

### Round 6 results (2026-12-05): r6 rejected, round 3 stays; frontier models lead on real asks

Approved cap $25; spent **$22.53**: HF Jobs $6.72 (train `hf-6b13f042` $4.83, eval `hf-6b13fdff` $1.89) + APIs $15.81
(frontier). Nothing promoted or uploaded: r6 failed both gates, so the candidates repo was not touched. Hub main, tags,
demo pin and submission.yaml untouched. Private dataset `singularity-layer/MARC-train-r6-private` (rev 9ba284eb, config
`capability_gap`). Checkpoint `hf://buckets/singularity-layer/marc-runs/round6/r6/sft/checkpoint-634` (634 steps,
train loss 0.381). Gate: `python3 -m marc.round6_report --cand r6=marc/reports/round6/r6 --rows <realworld.jsonl>`
(`marc/reports/round6/summary.json`).

| Metric | r3 | r6 |
|---|---:|---:|
| Main EM / single / workflow | 0.932 / 0.946 / 0.855 | 0.923 / 0.934 / 0.835 |
| Held-out dev EM | 0.927 | 0.927 |
| Order consistency (3-seed) | 0.936 | 0.947 |
| Abstain recall / precision | 0.953 / 0.953 | 0.960 / 0.973 |
| Token ECE | 0.0234 | 0.0262 |
| MMLU (3-seed) / ARC | 0.476 / 0.667 | 0.458 / 0.678 |
| Typed-decisions (Laya bench) | 0.760 | 0.766 |
| Real-world v2 (53) | 0.679 (7/25 false picks, 5/22 give-ups) | 0.717 (7/25, 4/22) |
| Holdout (49, not gated) | 0.490 | 0.408 |

- Strict: FAIL (EM, single, workflow, violations 0.015->0.022, valid workflow, ECE, typed acc, MMLU worse).
  Relaxed: FAIL (single, workflow, valid workflow and MMLU drop 1 point or more; main EM went down).
- The capability-gap rows did not fix the target: false picks stayed 7/25. Real-world +2 is churn: 4 rows fixed (one
  false pick now abstains, one clarify now picks, two better picks), 2 broken (both other-service picks). The holdout
  lost 4 rows. 278 template rows are too few and too templated to move real asks.
- Frontier (`marc/reports/frontier/summary.md`): every hosted model beats MARC on real asks (real-world v2 0.85-0.98,
  holdout 0.65-0.90) and makes 0-2 false picks vs MARC's 7. On a 150-row main-eval sample Gemini 3.8 Flash 0.953 and
  Sonnet 5.5 0.940 beat r3 0.907. Main-150 ran on 5 of 10 models only (budget).

### Round 6 prep (2026-12-05, $0, local Mac only): real-world v2 key, diagnosis, steering (rejected)

- **Real-world v2 key** (`marc/reports/realworld_v2/`, `python3 -m marc.realworld_v2_report`): all 53 rows hand
  reviewed, every valid answer listed, 20 rows changed (7 ambiguous: abstain and a pick both accepted), reason per
  row. Rescored from saved outputs: GPT-6.1-Terra 0.755 -> 0.849, r3 0.585 -> 0.679, r1 0.509 -> 0.585,
  xMESH 0.340 -> 0.396. r3 misses: 7 false picks, 5 give-ups where one service clearly fits, 5 other.
- **Diagnosis** (`marc/research/steering/diagnosis.json`): of 1,500 r3 abstain rows only 10 (strict) to 28
  (looser regex) are "a needed capability is missing from every candidate"; ~1,066 are budget/other limits, ~424
  mixed. Real-ask-shaped rows (no context, no structured limits, no budget): 7 of 9,999 (6 clarify, 1 single).
- **Steering** (`marc/research/steering/RESEARCH.md`): best foldable method = conditional rank-1 `down_proj` edit
  (vLLM Qwen3.5 has no o_proj/down_proj bias, so plain vector adds do not ship). Tested locally at layers 11/17 and
  3 strengths: it trades false picks for give-ups, real-world v2 flat (35/53 both, MLX bf16), main sample EM
  0.913 -> 0.904. Rejected. Hub main, demo, submission.yaml untouched. Local env: `~/wt/marc-v2` (uv venv, MLX
  copies; Qwen3.5 needs `model_type: qwen3_5` in a copied config for `mlx_lm convert`). Torch MPS prefill uses the
  slow reference Gated DeltaNet path (~5 s/row); MLX bf16 runs ~4 s/decision at 8 in flight.
- **Round 6 data, prepared, NOT trained** (`marc/r6_data.py`, config `marc/configs/sft_qwen35_0.8b_r6.yaml`):
  template "none fits / exactly one fits" pairs in the real-ask shape from train-side catalog listings, seed 6.
  The ask was ~1,000 pairs; a hand audit of the abstain rows kept only 139 clean pairs (278 rows, 20 features),
  because short directory listings leave most features unstated (Manychat has WhatsApp, Hetzner has GPUs,
  meeting assistants transcribe, ...), and a wrong "not listed, so abstain" label teaches exactly the give-up
  error. r3 gets 51/80 of a 40-pair sample (15 false picks, 14 give-ups): real headroom.
  To run (not done; ~$7 on 1x H200): (1) `hf repos create singularity-layer/MARC-train-r6-private --repo-type
  dataset --private`, upload `~/wt/marc-v2/r6data/capability_gap_rows.jsonl` as config `capability_gap`;
  (2) train with the r6 config from base, same Halo `sft.py` and image as r3 (~$4.8); (3) round 3 gate eval
  (~$1.8) + real-world v2 and the 49-row holdout (~$0.3); candidates go to the private candidates repo only.

### Round 5 (2026-12-05): steps 1-2 of `marc/research/IMPROVE_PLAN.md` — both candidates rejected, round 3 stays

Founder approved about $9; hard cap $12. Spent **$9.47**: HF Jobs $8.21 (TIES eval 1.44, r5a train 4.75, r5a eval 1.75,
holdout scoring on A10G 0.27) + API $1.26 (holdout labelling). Nothing promoted: Hub main, tags, demo pin and
submission.yaml untouched. Candidates sit in a new **private** repo `singularity-layer/Singularity-MARC-0.8B-r5-candidates`
(branches `ties-r1r3`, `r5a`); holdout in private dataset `singularity-layer/MARC-realworld-holdout-r5`.
Full table + verdicts: `marc/reports/round5/summary.json` (`python3 -m marc.round5_report`).

- **TIES r1+r3** (`marc/ties_merge.py`, density 0.5, lambda 1.0, in-job): single 0.952, order 0.950 up, but workflow
  0.830, valid workflow 0.86, typed-decisions 0.699, MMLU 0.463 down; real-world 0.585 (= r3). Fails strict and relaxed.
  Note: bf16 deltas tie in magnitude, so the trim kept ~55%/52% of entries, not 50%.
- **r5a** (`marc/r5_data.py`, `marc/configs/sft_qwen35_0.8b_r5.yaml`; 607 steps, 7.40M tokens vs r3 622): EM 0.932 (=),
  single 0.956, order 0.948, ECE 0.0226, abstain precision 0.972, typed-decisions 0.770 up; held-out 0.922, workflow
  0.840, abstain recall 0.940, MMLU 0.455 down; **real-world 0.585 -> 0.453**: it picks a service on 18 of 29 "nothing
  fits" asks (r3: 8). Likely cause: the sparse-shaped rows (672 sparse rewrites + 490 near-miss) make "no context and
  no structured limits" look like a pick-one task; near-miss abstains only fire when a keyword is literally absent,
  which real asks never show. Fails strict and relaxed.
- Deviations from the plan: sparse share is 6.9% (not 10%), equal per mode, because only 336 single rows passed the
  "every hard constraint stated in the NL text" check; near-miss = 245 templated pairs from train-side real catalog
  services, no paid labelling; the ~250 harvested real-ask training rows were not built (budget).
- **Fresh holdout (49 rows, not 100):** 491 new posts (earlier URLs excluded) -> 190 requests -> 49 with two-labeler
  agreement. Nebius Qwen3-30B timed out, so extraction/pick used Mistral ministral-14b (`MARC_RW_CHEAP`). EM: r3 0.490,
  r5a 0.408, TIES 0.388, r1 0.327 (`marc/reports/round5/holdout/`). First look only; not used for any choice.
- Gotcha: `hf jobs run ... IMAGE bash -lc "..."` drops `-lc` (exit 127); put `--` before the command.
