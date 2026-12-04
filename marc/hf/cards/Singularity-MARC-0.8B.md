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

## Results

### MARC-eval-unseen, full decisions

1,000 requests; every candidate brand is unseen in training. Greedy decoding; the three eval seeds give identical
MARC scores. Same prompt and scorer for every model.

| | Qwen3.5-0.8B (base) | Qwen3.8-27B (hosted) | **MARC-0.8B** |
|---|---:|---:|---:|
| Exact decision match | 0.261 | 0.871 | **0.926** |
| single / workflow | 0.520 / 0.005 | 0.924 / 0.720 | **0.962 / 0.820** |
| abstain / clarify | 0.000 / 0.000 | 0.793 / 0.973 | **0.900 / 0.973** |
| Valid workflow (does the job, may differ from the reference) | 0.010 | 0.735 | **0.850** |
| Hard-constraint violations | 42.3% | 3.7% | **2.3%** |
| Abstain precision / recall | 0.00 / 0.00 | 0.83 / 0.79 | **0.98 / 0.90** |
| Clarify precision / recall | 0.00 / 0.00 | 0.93 / 0.97 | **1.00 / 0.97** |
| Same decision when candidates are reordered | 0.29-0.35 | not run | **0.94-0.95** |
| Calibration ECE (confidence vs correctness) | 0.122 | 0.050 | **0.023** |

ECE uses each model's best available confidence: the decision-token probability for MARC and its base, the stated
confidence for the hosted model.

A frontier model on a 120-row stratified sample (60 single, 24 workflow, 18 abstain, 18 clarify), same prompt:
GPT-6.1-Terra via OpenRouter scores 0.767 exact match with no violations but abstains too often (abstain precision
0.44); MARC scores 0.942 and Qwen3.8-27B 0.908 on the same rows.

**Workflow misses, split.** A workflow is "valid" when its DAG has no cycle, uses only feasible services, covers every
required capability and keeps every ordering the reference imposes. Of MARC's 36 workflow misses, 7 are valid
alternatives to the reference answer and 29 are real mistakes: 24 miss a capability or put a step in the wrong order,
3 use a service the hard constraints rule out, 2 abstain.

**Calibration.** MARC's stated `confidence` copies the confidence style of the data's authors and does not rank its
errors (AUROC 0.435). The probability the model gives its own decision fields does: ECE 0.023, Brier 0.053, AUROC
0.857, with no retraining. The eval command reports both; the demo API returns the second.

### Typed decisions, every model on the same payload

Typed-decision models answer fixed questions and cannot write a workflow, so every model answers two typed questions per
row: the decision mode, and for a single pick, which candidate. Generative answers are projected onto the same two.

| Model | Size | Typed accuracy | Mode | Single pick | Per call |
|---|---:|---:|---:|---:|---|
| **MARC-0.8B** | 0.8B | **0.960** | **0.977** | **0.962** | ~0.02 s batched (vLLM, H200) |
| Jev 1.14 (TypeSafe API) | hosted | 0.906 | 0.926 | 0.932 | 0.39 s, $0.00016 |
| Qwen3.8-27B (Nebius) | 27B | 0.881 | 0.903 | 0.924 | 1.5 s, $0.0026 |
| Cloudflare clef-flash | 9B | 0.767 | 0.829 | 0.862 | 0.16 s, H200 |
| Kev-0.8B | 0.8B | 0.600 | 0.686 | 0.698 | 0.16 s, H200 |
| Qwen3.5-0.8B (base) | 0.8B | 0.364 | 0.531 | 0.520 | batched |
| Singularity-xMESH-0.8B | 0.9B | 0.333 | 0.492 | 0.582 | 0.12 s, H200 |
| Laya, Router default | 0.4B | 0.212 | 0.399 | 0.088 | 0.02 s, H200 |

Latency is context, not a like-for-like race: typed models ran one request at a time, MARC ran batched in vLLM, hosted
models include the network.

### Laya's own benchmark (out of domain)

`LocalLLaMA/typed-decisions` all/test: 400 cases and 2,000 typed decisions about agent traces, customer service,
invoices and security incidents, scored with the benchmark's own metrics. No model here trained on it, and its states
share no text with MARC-train (0 exact string matches; at most 1.1% of any test state's 8-grams). Our harness
reproduces the published Jev (0.738 vs 0.727) and Laya (0.361 vs 0.362) numbers.

| Model | Accuracy | KL from gold | Brier | ECE |
|---|---:|---:|---:|---:|
| Jev 1.14 | 0.738 | 1.164 | 0.156 | 0.054 |
| Cloudflare clef-flash | 0.700 | 0.210 | 0.111 | 0.010 |
| Singularity-xMESH-0.8B | 0.476 | 1.055 | 0.405 | 0.293 |
| Kev-0.8B | 0.460 | 0.350 | 0.196 | 0.041 |
| Qwen3.5-0.8B (base) | 0.415 | 0.697 | 0.357 | 0.241 |
| **MARC-0.8B** | 0.397 | 1.332 | 0.510 | 0.371 |
| Laya (Router) | 0.361 | 0.573 | 0.316 | 0.175 |

MARC beats Laya on Laya's benchmark by accuracy, but not the general decision models: it is a specialist for service
selection and loses a little to its own base on generic triage. Laya's typed-decisions variant, trained on this
benchmark's train split, publishes 0.766; we did not train on it.

### No general regression

| | Qwen3.5-0.8B | MARC-0.8B |
|---|---:|---:|
| ARC-Challenge (1,172) | 0.620 | 0.660 |
| MMLU, 1,000-question samples, seeds 0 / 1 / 2 | 0.454 / 0.481 / 0.442 | 0.458 / 0.519 / 0.426 |

## Training

- Halo SFT, full fine-tune of the text tower (`text_only_model: true`), recipe `marc/configs/sft_qwen35_0.8b.yaml`.
- Data: `singularity-layer/MARC-train` default config: 9,999 MARC decisions, 3,000 tool-decision warm-up rows
  (AgentToolDecisions-180K, CC BY 4.0), 1,773 general instruction rows (OpenAssistant oasst2); 2% held out for eval loss.
- 2 epochs, 542 steps, packed rows of 8,192 tokens, 131k tokens per step, learning rate 2e-5 cosine, 20 warm-up steps,
  AdamW (Halo's bf16 AdamW), seed 42. One H200 on Hugging Face Jobs, 38.5 minutes of training. Final eval loss 0.433.
- A second round that trained the workflow and abstain rows twice (`sft_qwen35_0.8b_r2.yaml`) lowered exact match
  (0.918) and MMLU, so this round-1 checkpoint is the release.

Reproduce (Halo image, from the root of the code repository):

```bash
python scripts/training/sft.py marc/configs/sft_qwen35_0.8b.yaml --output_dir=/tmp/marc-sft
python -m marc.eval_model --backend vllm --model <checkpoint> --schema-hint --output /tmp/marc-eval/marc.json
python -m marc.typed_bench --runtime vllm --model <checkpoint> --out-dir /tmp/typed-bench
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
- The `confidence` field the model writes does not rank its errors (AUROC 0.435); use the probability of the decision
  tokens instead (ECE 0.023, AUROC 0.857), as `marc.eval_model` and the demo API do.
- Out of domain (Laya's typed-decisions benchmark) it is not better than its base model.
- English only; requests up to about 7k tokens were trained.

## Attribution

Base model `Qwen/Qwen3.5-0.8B` (Apache-2.0). Training data and its third-party sources: see the dataset card. Data
authors: gpt-oss-120b, DeepSeek-V4-Flash, GLM-5.3-Flash; graders: GLM-5.3-Flash, Mistral Large 3.

Team lead: @ivaavimusic
