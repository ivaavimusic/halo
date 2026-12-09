---
license: other
license_name: mixed-per-row
license_link: https://github.com/ivaavimusic/halo/blob/main/marc/THIRD_PARTY_NOTICES.md
language:
- en
pretty_name: MARC train (multi-protocol agentic service decisions)
task_categories:
- text-generation
tags:
- agents
- tool-selection
- service-selection
- x402
- mcp
- decision-model
- white-circle-halo-competition
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
- config_name: marc
  data_files:
  - split: train
    path: subsets/marc/train.jsonl
- config_name: warmup_tool_decision
  data_files:
  - split: train
    path: subsets/warmup_tool_decision/train.jsonl
- config_name: general_instruction
  data_files:
  - split: train
    path: subsets/general_instruction/train.jsonl
---

# MARC train

**Built for the White Circle Halo Competition** (`ft-hf` track) to post-train
[`singularity-layer/Singularity-MARC-0.8B`](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B) from
`Qwen/Qwen3.5-0.8B` with [Halo](https://github.com/whitecircle/halo). Held-out evaluation set:
[`singularity-layer/MARC-eval-unseen`](https://huggingface.co/datasets/singularity-layer/MARC-eval-unseen).

MARC is a fast service routing model for software agents. Given a request (intent, natural-language and structured
constraints, budget, context) and a set of candidate services from any protocol (REST, MCP, x402 pay-per-request,
GraphQL, CLI, cloud, workflow nodes) with real-world evidence, it returns one JSON decision: a **single** pick, a
**workflow** DAG, **abstain** (nothing satisfies the hard constraints) or **clarify** (the answer depends on a fact the
request leaves out).

## Contents ({total} rows)

| Subset (config) | Rows | Source | License |
|---|---|---|---|
| `marc` | {n_marc} | generated for this project (below) | Apache-2.0 |
| `warmup_tool_decision` | {n_warmup} | MaziyarPanahi/AgentToolDecisions-180K (train split; upstream NVIDIA When2Call, Nemotron-SFT-Agentic-v2) | CC BY 4.0 (per-row `license`) |
| `general_instruction` | {n_general} | OpenAssistant/oasst2, human-written, top-ranked replies | Apache-2.0 |

`default` is all three, shuffled: the SFT mix. Every row has `messages` (system/user/assistant) plus `license`,
`source`, and for MARC rows the full `request_json`, `expected_decision_json`, hidden `label_meta_json` (the
formalised natural-language constraints and the checks behind the label) and `provenance_json` (author and grader
model, provider, model revision, prompt template id, validator version).

MARC mix: {marc_mix}. Workflow shapes: {topologies}.

## How MARC rows were made

1. **Catalog**: {catalog_services} services from 21 public registries (public-apis, APIs.guru, Zapier, n8n, Pipedream,
   MCP directories, Coinbase x402 Bazaar, cloud price lists, OpenRouter, ...). {evidence_services} services carry
   grounded real-world evidence gathered with Firecrawl search, public statuspage.io JSON and HN Algolia: review
   scores with platform, scale, count and date; pricing excerpts; status pages; reported issues. A number is kept
   only if it appears verbatim, in the right form, in the snippet it cites. Missing evidence is recorded as missing.
2. **Brand-level split**: services are grouped by brand and provider; a group goes wholly to train or to eval.
3. **Authoring**: an open-weight model (gpt-oss-120b, DeepSeek-V4-Flash-0731, GLM-5.3-Flash) writes one scenario
   around 2-4 real seed services (their evidence untouched) plus fictional competitors, the gold decision and hidden
   label metadata. Ids are replaced by opaque ids and candidates are shuffled.
4. **Code validator**: hard constraints (structured and formalised natural-language), budget, DAG validity and
   per-step capabilities, abstain only when nothing is feasible, clarify only when two readings give different
   answers, a price role per single pick (the answer is the cheapest candidate at chance rate), no claims that a
   real service is malicious, no generation vocabulary in visible text; one repair round with the errors.
5. **Blind grader** from a different model family (GLM-5.3-Flash or Mistral Large 3) decides the same request; the
   row is kept only if it reaches the same decision (same services and DAG edges) and rates it realistic and
   clear-cut.
6. **Selection**: mode quotas; single picks chosen so cheapest / top-rated / first-listed rates sit at chance;
   theme caps (region clarify <= 25%, payment-rule abstain <= 40%).

## Quality checks (from the build report)

| Check | Result |
|---|---|
| Mix (single / workflow / abstain / clarify) | {mix_line} |
| Single-pick shortcuts vs chance | cheapest {sc_cheap}, top-rated {sc_top}, first-listed {sc_first}, chance {sc_chance} |
| Accepted / attempted (three-way validation) | {accepted} / {attempted} ({pass_rate}) |
| Exact / near duplicates vs eval (MinHash, Jaccard >= 0.6) | {dup_exact} / {dup_near} |
| White Circle policy screen (harmful request, harmful assistance, planted-instruction following) | {screen_line} |

## Limitations

- Scenarios are synthetic; real seed services are real but competitors are fictional.
- Evidence extraction can keep a non-complaint snippet as a "reported issue".
- Payment-rule wording is frequent in workflow rows ({wf_payment}).
- Labels come from LLM agreement plus code checks; they are not human-verified.

## Models and attribution

Authors: `openai/gpt-oss-120b` (Apache-2.0), `deepseek-ai/DeepSeek-V4-Flash-0731` (MIT), `zai-org/GLM-5.3-Flash`
(MIT). Graders: the same plus `mistral-large-2512` (Mistral Large 3, Apache-2.0). Evidence extraction:
`Qwen/Qwen3-30B-A3B-Instruct-2507` (Apache-2.0). Inference via Nebius Token Factory, Baseten and Mistral; search via
Firecrawl. Third-party data: see `THIRD_PARTY_NOTICES.md` in the code repository.

Team lead: @ivaavimusic
