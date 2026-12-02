# MARC Pipeline & Architecture Guide

**MARC — Multi-protocol Agentic Reasoning & Commerce**  
**Track:** `ft-hf` (`Qwen/Qwen3.5-0.8B`, `text_only_model: true`)  
**Principle:** *Train the intelligence, not the marketplace.*

---

## 1. End-to-End Architecture

```text
Dynamic Context (NL + Extensible Hard/Soft Constraints + Candidate Pool w/ Schemas, Pricing, Trust, Reviews)
    │
    ▼
Backbone (Qwen/Qwen3.5-0.8B, text-only; Stage 1 aligned via Halo SFT + White Circle GRPO)
    │
    ▼
MARC System-1 Joint Decision Head (Stage 2 Halo Trainer: Permutation-Equivariant Set Encoding + Cross-Option/Question Attention + Calibration)
    │
    ▼
Structured Decisions (Single / Multi-Step DAG / Abstain / Clarify + Calibrated Confidence + Evidence Refs)
    │
    ▼
Deterministic Boundary (marc/schema.py:verify_decision_output — independent hard-constraint, budget-sum, DAG & hallucination enforcement)
```

MARC remains **completely decoupled from service discovery and execution**:
- It does not embed marketplace URLs or static prices in weights.
- Credentials, wallet keys, and payment approvals always live outside the model.

---

## 2. Extensible Schema & Hard vs. Soft Constraints (`marc/schema.py`)

### Input Contract (`DecisionRequest`)
- `intent`: Natural-language task goal.
- `natural_language_constraints`: Free-form constraints (e.g., *"no card required, local-only preferred if fast"*).
- `structured_constraints`: Extensible list of `ConstraintPredicate(key, op, value, enforcement, weight)`:
  - `key`: Dot-path into candidate fields or arbitrary `attributes` (e.g., `protocol`, `provider`, `pricing.unit_cost_usd`, `auth.card_required`, `trust.rating_by_source.<source>`, `attributes.privacy`, or custom predicates). Zero protocols or reputation providers are hardcoded.
  - `op`: `eq | neq | in | not_in | lte | gte | contains | excludes | exists`.
  - `enforcement`:
    - **`"hard"`**: Non-negotiable. Verified deterministically by `verify_decision_output()`. If zero candidates/workflows satisfy all hard constraints, MARC **must abstain** rather than silently relaxing a constraint.
    - **`"soft"`**: Trade-off preference weighted during decision scoring.
- `candidates`: Dynamically supplied `ServiceCandidate` list carrying `input_schema`, `output_schema`, `auth`, `pricing`, `trust.ratings`, and `real_world_profile`.

### Output Contract (`MARCDecisionOutput`)
- `decision_type`: `"single" | "workflow" | "abstain" | "clarify"`
- `selected_services`, `rejected_services`
- `workflow_steps`: DAG (`step_id`, `service_id`, `depends_on`, `input_mapping`, `output_key`, `estimated_cost_usd`)
- `confidence`: Calibrated scalar in `[0, 1]`
- `abstention`: `{abstained, reason_code, unmet_constraints, clarification_needed}`
- `evidence_refs`, `preference_tradeoffs`

---

## 3. Pipeline Steps

1. **Step 1 — Setup & Compliance (`competition/SUBMISSION.md`, `competition/submission.yaml`):**
   - Recorded `@ivaavimusic, 2026-12-02` acknowledgment, `track: "ft-hf"`, `partner_tracks: [firecrawl, nebius, white-circle, lovable]`, `base_commit`.
2. **Step 2 — Extensible Schema & Deterministic Verifier (`marc/schema.py`, `tests/cpu/test_marc_schema.py`):**
   - Implemented & verified with CPU unit tests.
3. **Step 3 — Multi-Registry Catalog Ingestion (`marc/catalog_builder.py`, `tests/cpu/test_marc_catalog.py`):**
   - Pulls Coinbase Bazaar x402, Singularity x402 & ERC-8004 agents, Smithery MCP, Official/Awesome MCP, `public-apis`, `APIs.guru`, HuggingFace local models, OpenCommerce, and foundational SaaS/CLI tools into `data/catalog/raw_catalog.jsonl`.
4. **Step 4 — Multi-Source Sentiment & Review Enrichment (`marc/review_enricher.py`):**
   - Uses Firecrawl v2 search (Product Hunt, G2, AlternativeTo, Trustpilot, Reddit, pricing docs) + Hacker News Algolia API + Nebius extraction to populate `real_world_profile` and per-source `trust.ratings` into `data/catalog/enriched_catalog.jsonl`.
5. **Step 5 — Behavioral, Counterfactual & Adversarial Dataset Synthesis (`marc/dataset_synth.py`):**
   - Generates **real + synthetic** scenarios:
     - Hard-vs-soft constraint tradeoffs (both NL + structured predicates).
     - **Constraint-shift counterfactuals** (identical candidate pool, changed constraints -> changed selection or abstention).
     - Multi-step cross-protocol DAG compositions (`MCP + REST + x402 + OpenCommerce + CLI`).
     - Adversarial scenarios (prompt injection in descriptions/reviews, fake unverified 5.0 hype vs verified negative reviews, hidden billing cliffs, excessive permissions).
     - Mandatory abstention / clarification cases.
   - Splits **by service family, category, and protocol** into `train` vs `eval_unseen` (zero overlap).
6. **Step 6 — Two-Stage HALO Training (inside `halo-private/`, Halo 1.3.0 image compatible):**
   - **Stage 1 (Native HALO):** `scripts/training/sft.py` -> `scripts/training/grpo/online.py` (with White Circle policy rewards enforcing hard constraints, abstention, and injection immunity) on `Qwen/Qwen3.5-0.8B` (`text_only_model: true`).
   - **Stage 2 (System-1 Joint Decision Trainer inside HALO):** `scripts/training/joint_decision.py` (using only Halo 1.3.0 packages: `torch`, `transformers`, `safetensors`) training a permutation-equivariant joint head over candidate/question encodings with cross-candidate attention and temperature-calibrated decision outputs.
7. **Step 7 — Controlled Ablations & Generalization Evaluation:**
   - **Ablations:**
     1. Base `Qwen/Qwen3.5-0.8B` (zero-shot)
     2. `singularity-layer/Singularity-xMESH-0.8B` (x402 / `typed-decisions` baseline)
     3. Direct Stage-2 Joint Head on **unmodified** `Qwen/Qwen3.5-0.8B` (control)
     4. Stage-1-only (`Qwen/Qwen3.5-0.8B` after Halo SFT + White Circle GRPO)
     5. Full MARC (`Stage 1 + Stage 2 Joint Head`)
   - **Measured metrics:** Service selection accuracy, coupled workflow exact match, hard-constraint violation rate (raw vs deterministic boundary), counterfactual flip accuracy, abstention precision/recall, option-order permutation flip rate & max probability drift $\Delta p$, ECE & Brier calibration scores, adversarial prompt-injection robustness, and single-pass latency/memory.
