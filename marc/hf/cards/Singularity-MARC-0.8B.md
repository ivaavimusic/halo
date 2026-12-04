---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
datasets:
- singularity-layer/MARC-train
- singularity-layer/MARC-eval-unseen
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- agents
- tool-selection
- service-selection
- decision-model
- x402
- mcp
- halo
- white-circle-halo-competition
---

# Singularity-MARC-0.8B

**Built for the White Circle Halo Competition** (`ft-hf` track): `Qwen/Qwen3.5-0.8B` post-trained with
[Halo](https://github.com/whitecircle/halo) on
[`singularity-layer/MARC-train`](https://huggingface.co/datasets/singularity-layer/MARC-train).

MARC (Multi-protocol Agentic Reasoning & Commerce) chooses services for software agents. It reads one JSON request
(intent, natural-language and structured constraints, budget, context, and 2 to 10 candidate services from any protocol:
REST, MCP, x402 pay-per-request, GraphQL, CLI, cloud, workflow nodes, with real-world evidence) and writes one JSON
decision: a **single** pick, a **workflow** DAG, **abstain** (nothing satisfies the hard constraints) or **clarify**
(the answer depends on a fact the request leaves out), with rejected candidates, a confidence and a short rationale.

## Results on MARC-eval-unseen

1,000 held-out rows (single 500, workflow 200, abstain 150, clarify 150). Every candidate brand in the eval is absent
from training (brand-level split), and no eval row is an exact or near duplicate of a training row. Decisions are greedy,
so the MARC metrics are identical across the three eval seeds; the seed changes only the permutation subset and the MMLU
sample.

### Same prompt, full decision (generative models)

Every model gets the same system prompt plus a one-paragraph output schema, and the same scorer
(`python -m marc.eval_model`, `marc/model_scoring.py`).

| Metric | Qwen3.5-0.8B (base) | Qwen3.8-27B (hosted, general) | **Singularity-MARC-0.8B** |
|---|---:|---:|---:|
| Exact decision match (mode + services + DAG edges) | 0.261 | 0.871 | **0.926** |
| Exact match: single / workflow | 0.520 / 0.005 | 0.924 / 0.720 | **0.962 / 0.820** |
| Exact match: abstain / clarify | 0.000 / 0.000 | 0.793 / 0.973 | **0.900 / 0.973** |
| Hard-constraint violation rate (all rows) | 0.423 | 0.037 | **0.023** |
| Abstain precision / recall | 0.00 / 0.00 | 0.83 / 0.79 | **0.98 / 0.90** |
| Clarify precision / recall | 0.00 / 0.00 | 0.93 / 0.97 | **1.00 / 0.97** |
| Valid JSON decision | 0.885 | 0.970 | **0.997** |
| Candidate-order consistency (300 rows reordered) | 0.29-0.35 | not run | **0.94-0.95** |
| Calibration of stated confidence: ECE / Brier | 0.565 / 0.548 | **0.050 / 0.091** | 0.108 / 0.086 |

A "hard-constraint violation" is a decision that selects a candidate the hard constraints rule out (structured,
natural-language, judged-unsafe listings, or the budget) or a service that is not a candidate.

### Typed-decision comparison (all models, same payload)

Typed-decision models (SystemOne-style) cannot write a workflow, so every model answers the same two typed questions per
row: the decision mode and, for a single pick, which candidate. Generative models are projected onto the same answers
(`marc/typed_decisions.py`).

| Model | Params | Typed accuracy | Mode accuracy | Single-pick accuracy | Latency per call (H200, batch 1 unless noted) |
|---|---:|---:|---:|---:|---|
| [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya), Router default (pip 0.5.12) | 0.4B | 0.212 | 0.399 | 0.088 | 0.02 s |
| Laya multilingual, max_len 8192 | 0.3B | 0.204 | 0.531 | 0.184 | 0.08 s |
| [Singularity-xMESH-0.8B](https://huggingface.co/singularity-layer/Singularity-xMESH-0.8B) | 0.9B | 0.333 | 0.492 | 0.582 | 0.12 s |
| [jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b) (its own server) | 0.8B | 0.600 | 0.686 | 0.698 | 0.16 s |
| [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) | 9B | 0.767 | 0.829 | 0.862 | 0.16 s |
| Qwen3.8-27B (Nebius Token Factory) | 27B | 0.881 | 0.903 | 0.924 | 1.5 s p50 hosted, $0.0026 per call |
| Qwen3.5-0.8B (base) | 0.8B | 0.364 | 0.531 | 0.520 | 0.02 s batched (vLLM) |
| **Singularity-MARC-0.8B** | 0.8B | **0.960** | **0.977** | **0.962** | 0.02 s batched (vLLM) |

xMESH was given up to 8,192 tokens (its validated contract is 2,048; no state was cut). Laya's default English
checkpoint reads 512 tokens, so most requests are cut for it; its documented long-document setting is the second Laya
row. Jev is not in this table yet.

### General regression check (base vs trained, same prompts)

| Benchmark | Qwen3.5-0.8B | Singularity-MARC-0.8B |
|---|---:|---:|
| ARC-Challenge test (1,172, letter scoring) | 0.620 | 0.660 |
| MMLU test, 1,000-question samples, seeds 0 / 1 / 2 | 0.454 / 0.481 / 0.442 | 0.458 / 0.519 / 0.426 |

## Training

- Halo SFT, full fine-tune of the text tower (`text_only_model: true`), recipe `marc/configs/sft_qwen35_0.8b.yaml`.
- Data: `singularity-layer/MARC-train` default config: 9,999 MARC decisions, 3,000 tool-decision warm-up rows
  (AgentToolDecisions-180K, CC BY 4.0), 1,773 general instruction rows (OpenAssistant oasst2); 2% held out for eval loss.
- 2 epochs, 542 steps, packed rows of 8,192 tokens, 131k tokens per step, learning rate 2e-5 cosine, 20 warm-up steps,
  AdamW (Halo's bf16 AdamW), seed 42. One H200 on Hugging Face Jobs, 38.5 minutes of training. Final eval loss 0.433.

Reproduce (Halo image, from the root of the code repository):

```bash
python scripts/training/sft.py marc/configs/sft_qwen35_0.8b.yaml --output_dir=/tmp/marc-sft
python -m marc.eval_model --backend vllm --model <checkpoint> --schema-hint --output /tmp/marc-eval/marc.json
```

`--backend vllm` runs in Halo's vLLM image (`halo:vllm-0.32.0-1.3.0`); `--backend hf` runs in the training image.

## Use

The chat template is the base model's. Send the system prompt from any MARC-eval row and the request JSON as the user
message; generation starts after the empty think block the template adds.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("singularity-layer/Singularity-MARC-0.8B")
model = AutoModelForCausalLM.from_pretrained("singularity-layer/Singularity-MARC-0.8B", dtype="auto")
```

## Limitations

- Advisory router: it never executes, pays or signs anything. Enforce budgets, approvals and allowlists in code.
- The eval set comes from the same generation pipeline as the training data (different brands, no duplicates); rows were
  kept only when a blind grader from another model family agreed with the label, which favours clear-cut cases.
- Stated confidence is less calibrated than a large general model's (ECE 0.108) and does not rank errors (AUROC
  0.435 on the eval). Post-hoc scaling on the held-out split only flattens it, so none is shipped.
- English only; requests up to about 7k tokens were trained.

## Attribution

Base model `Qwen/Qwen3.5-0.8B` (Apache-2.0). Training data and its third-party sources: see the dataset card. Data
authors: gpt-oss-120b, DeepSeek-V4-Flash, GLM-5.3-Flash; graders: GLM-5.3-Flash, Mistral Large 3.

Team lead: @ivaavimusic
