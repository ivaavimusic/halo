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
This is **round 3** (`main`). Round 1, the first release, stays reachable at the tag
[`round1`](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B/tree/round1).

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
| Exact decision match | 0.261 | 0.871 | **0.932** |
| single / workflow | 0.520 / 0.005 | 0.924 / 0.720 | **0.946 / 0.855** |
| abstain / clarify | 0.000 / 0.000 | 0.793 / 0.973 | **0.953 / 0.967** |
| Valid workflow (does the job, may differ from the reference) | 0.010 | 0.735 | **0.890** |
| Hard-constraint violations | 42.3% | 3.7% | **1.5%** |
| Abstain precision / recall | 0.00 / 0.00 | 0.83 / 0.79 | **0.95 / 0.95** |
| Clarify precision / recall | 0.00 / 0.00 | 0.93 / 0.97 | **1.00 / 0.97** |
| Same decision when candidates are reordered | 0.29-0.35 | not run | **0.92-0.94** |
| Calibration ECE (confidence vs correctness) | 0.122 | 0.050 | **0.023** |

ECE uses each model's best available confidence: the decision-token probability for MARC and its base, the stated
confidence for the hosted model.

A frontier model on a 120-row stratified sample (60 single, 24 workflow, 18 abstain, 18 clarify), same prompt:
GPT-6.1-Terra via OpenRouter scores 0.767 exact match with no violations but abstains too often (abstain precision
0.44); MARC scores 0.958 (round 1: 0.942) and Qwen3.8-27B 0.908 on the same rows.

**Workflow misses, split.** A workflow is "valid" when its DAG has no cycle, uses only feasible services, covers every
required capability and keeps every ordering the reference imposes. Of MARC's 29 workflow misses, 7 are valid
alternatives to the reference answer and 22 are real mistakes (round 1: 36 misses, 29 real).

**Calibration.** MARC's stated `confidence` copies the confidence style of the data's authors and does not rank its
errors (AUROC 0.436). The probability the model gives its own decision fields does: ECE 0.023, Brier 0.044, AUROC
0.879, with no retraining. The eval command reports both; the demo API returns the second.

### Typed decisions, every model on the same payload

Typed-decision models answer fixed questions and cannot write a workflow, so every model answers two typed questions per
row: the decision mode, and for a single pick, which candidate. Generative answers are projected onto the same two.

| Model | Size | Typed accuracy | Mode | Single pick | Per call |
|---|---:|---:|---:|---:|---|
| **MARC-0.8B** | 0.8B | **0.961** | **0.979** | **0.946** | 0.03 s batched, 0.46 s alone (vLLM, H200) |
| Jev 1.14 (TypeSafe API) | hosted | 0.906 | 0.926 | 0.932 | 0.39 s, $0.00016 |
| Qwen3.8-27B (Nebius) | 27B | 0.881 | 0.903 | 0.924 | 1.5 s, $0.0026 |
| Cloudflare clef-flash | 9B | 0.767 | 0.829 | 0.862 | 0.16 s, H200 |
| Kev-0.8B | 0.8B | 0.600 | 0.686 | 0.698 | 0.16 s, H200 |
| Qwen3.5-0.8B (base) | 0.8B | 0.364 | 0.531 | 0.520 | batched |
| Singularity-xMESH-0.8B | 0.9B | 0.333 | 0.492 | 0.582 | 0.12 s, H200 |
| Laya, Router default | 0.4B | 0.212 | 0.399 | 0.088 | 0.02 s, H200 |

Latency is context, not a like-for-like race: typed models ran one request at a time, MARC ran batched in vLLM, hosted
models include the network.

### Laya's own benchmark

`LocalLLaMA/typed-decisions` all/test: 400 cases and 2,000 typed decisions about agent traces, customer service,
invoices and security incidents, scored with the benchmark's own metrics. Our harness reproduces the published Jev
(0.738 vs 0.727) and Laya (0.361 vs 0.362) numbers.

**Round 3 trained on this benchmark's train split** (5,860 rows, Apache-2.0); the test split was never trained on, and
every training row was checked against it (exact and 8-gram near-duplicates removed: 140 rows). So MARC's 0.760 is an
in-distribution number, comparable to Laya's typed-decisions variant that also trained on the train split (published
0.766), not to the zero-shot models below it. Round 1, which did not train on it, scored 0.397.

| Model | Trained on its train split | Accuracy | KL from gold | Brier | ECE |
|---|---|---:|---:|---:|---:|
| Laya typed-decisions (published) | yes | 0.766 | | | |
| **MARC-0.8B (round 3)** | yes | **0.760** | 0.496 | 0.142 | 0.055 |
| Jev 1.14 | no | 0.738 | 1.164 | 0.156 | 0.054 |
| Cloudflare clef-flash | no | 0.700 | 0.210 | 0.111 | 0.010 |
| Singularity-xMESH-0.8B | no | 0.476 | 1.055 | 0.405 | 0.293 |
| Kev-0.8B | no | 0.460 | 0.350 | 0.196 | 0.041 |
| Qwen3.5-0.8B (base) | no | 0.415 | 0.697 | 0.357 | 0.241 |
| MARC-0.8B (round 1) | no | 0.397 | 1.332 | 0.510 | 0.371 |
| Laya (Router) | no | 0.361 | 0.573 | 0.316 | 0.175 |

### Real posted questions (MARC-realworld, 53 rows)

To check MARC beyond synthetic rows: 302 real posts asking which service to use (Ask HN, Software Recommendations
Stack Exchange, Reddit and GitHub), 142 of them turned into requests with 2 to 10 real catalog candidates, and an
answer key kept only where two labelers from different families (DeepSeek V4.1 Flash, Mistral Large 3) agreed: 53 rows
(23 single, 29 abstain, 1 workflow). No overlap with MARC-train. Not published yet.

| | Exact match | Mode | Single pick | Picked when nothing fits |
|---|---:|---:|---:|---:|
| GPT-6.1-Terra (OpenRouter) | 0.755 | 0.811 | 0.478 | 0/29 |
| **MARC-0.8B (round 3)** | **0.585** | 0.679 | 0.478 | 8/29 |
| MARC-0.8B (round 1) | 0.509 | 0.660 | 0.478 | 11/29 |
| Singularity-xMESH-0.8B (mode + pick only) | | 0.528 | 0.130 | |
| Qwen3.5-0.8B (base) | 0.113 | 0.377 | 0.261 | 22/29 |

On real requests MARC is far below its synthetic score: the "96%" holds for MARC-eval-unseen, not for open-ended real
asks. Its main miss is picking a service when the poster's limits are not stated by any candidate. The key is itself
imperfect (some agreed labels are arguable) and 53 rows is small.

### No general regression

| | Qwen3.5-0.8B | MARC-0.8B |
|---|---:|---:|
| ARC-Challenge (1,172) | 0.620 | 0.667 |
| MMLU, 1,000-question samples, seeds 0 / 1 / 2 | 0.454 / 0.481 / 0.442 | 0.466 / 0.534 / 0.429 |

### Round 1 vs final (round 3)

Round 3 is the final release. It is better on most metrics and slightly worse on a few; every number is on the same
rows and seeds.

| | Round 1 | Final (round 3) |
|---|---:|---:|
| Exact match / single / workflow | 0.926 / 0.962 / 0.820 | 0.932 / **0.946** / 0.855 |
| Abstain / clarify | 0.900 / 0.973 | 0.953 / **0.967** |
| Abstain precision / recall | 0.978 / 0.900 | **0.953** / 0.953 |
| Valid workflow / violations | 0.850 / 2.3% | 0.890 / 1.5% |
| Held-out dev split (192 rows) | 0.943 | **0.927** |
| Candidate-order consistency (3-seed mean) | 0.948 | **0.936** |
| Token-probability ECE / AUROC | 0.0233 / 0.857 | 0.0234 / 0.879 |
| Typed accuracy | 0.960 | 0.961 |
| ARC / MMLU 3-seed mean | 0.660 / 0.468 | 0.667 / 0.476 |
| typed-decisions test | 0.397 | 0.760 (trained on its train split) |
| MARC-realworld (53 real asks) | 0.509 | 0.585 |

Bold marks the drops.

### Speed and memory

Round-3 weights, the same 100 fixed MARC-eval-unseen rows on every machine (first 100 by id), measured 2026-12-04.
Latency is one request at a time; throughput is all 100 sent at once. GPU memory includes a vLLM KV cache fixed at
4 GiB on every card. Cost uses the Hugging Face Jobs hourly rate. Exact match on these 100 rows is 0.95 on every GPU.

| Hardware | Runtime | Precision | p50 / p95 per decision | Decisions/s batched | Peak memory | $ per 1k decisions | Run |
|---|---|---|---:|---:|---:|---:|---|
| 1x H200 | vLLM 0.32.0 | bf16 | 0.46 s / 0.83 s | 32.8 | 10.1 GB | $0.042 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12e08ddccc34da944e1587) |
| 1x A100 80GB | vLLM 0.32.0 | bf16 | 0.67 s / 1.18 s | 15.9 | 11.9 GB | $0.044 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12d6d0dccc34da944df5b1) |
| 1x A10G 24GB | vLLM 0.32.0 | bf16 | 1.21 s / 2.22 s | 5.7 | 8.3 GB | $0.049 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12e0a8dccc34da944e15d6) |
| 1x T4 16GB | vLLM 0.32.0 | fp16 | 3.07 s / 5.62 s | 0.92 | 9.3 GB | $0.121 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12d6dcdccc34da944df5c4) |
| HF CPU, 8 vCPU | transformers, fp32 | fp32 | over 2 min | did not finish 100 rows in 232 min | | | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12d84cdccc34da944dfa92) |
| MacBook, Apple M4, 16 GB | MLX (mlx-lm 0.32.2) | 4-bit | 7.0 s / 15.6 s | 0.16 | 3.1 GB | local | EM 0.92 |
| MacBook, Apple M4, 16 GB | MLX (mlx-lm 0.32.2) | 8-bit | 6.7 s / 12.3 s | 0.15 | 3.3 GB | local | EM 0.93 |
| MacBook, Apple M4, 16 GB | MLX (mlx-lm 0.32.2) | bf16 | 12.2 s / 23.7 s | 0.09 | 3.9 GB | local | EM 0.94 |

The Mac runs use `mlx_lm.server` with 8 concurrent requests; memory is the server's peak physical footprint. On the
Mac the 4-bit and 8-bit models lose 1 to 3 exact-match points on these rows. Not measured: H100 (no Hugging Face
Jobs flavour), L4 (no capacity on the day), llama.cpp (the converted GGUF stops on a state-shape assertion at load
time in build b9430).

## Training

- Halo SFT, full fine-tune of the text tower (`text_only_model: true`), recipe `marc/configs/sft_qwen35_0.8b_r3.yaml`.
- Data: `singularity-layer/MARC-train` configs `default` (9,999 MARC decisions, 3,000 tool-decision warm-up rows from
  AgentToolDecisions-180K, 1,773 general instruction rows from OpenAssistant oasst2), `typed_decisions` (5,860 rows,
  LocalLLaMA/typed-decisions train split) and `warmup_tool_decision_extra` (2,788 more AgentToolDecisions rows). MARC
  rows are about 75% of the tokens. 2% of each config held out for eval loss.
- 2 epochs, 622 steps, packed rows of 8,192 tokens, learning rate 2e-5 cosine, 20 warm-up steps, Halo's bf16 AdamW,
  seed 42.
- Hardware: one NVIDIA H200 on Hugging Face Jobs. Round 3: 43 minutes of training (54-minute job, $4.50). Round 1: 38.5
  minutes (job $4.42). All jobs, with cost, are in the code repository's `marc/runs/registry.jsonl`.
- Not released, each judged against the release with no tolerance: round 2 (workflow and abstain rows twice), round 4
  (one more epoch from round 3 on reordered-candidate rows plus replay) and weight averages of rounds 3 and 4. Each
  raised one or two metrics and lowered others. Training has stopped.

Reproduce (Halo image, from the root of the code repository):

```bash
python scripts/training/sft.py marc/configs/sft_qwen35_0.8b_r3.yaml --output_dir=/tmp/marc-sft
python3 -m marc.eval_model --backend vllm --model <checkpoint> --schema-hint --output /tmp/marc-eval/marc.json
python3 -m marc.typed_bench --runtime vllm --model <checkpoint> --out-dir /tmp/typed-bench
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
  kept only when a blind grader from another model family agreed with the label, which favours clear-cut cases. On
  real posted questions it scores 0.585 exact match, below GPT-6.1-Terra (0.755); it picks a service too often when
  nothing meets the poster's limits.
- The `confidence` field the model writes does not rank its errors (AUROC 0.436); use the probability of the decision
  tokens instead (ECE 0.023, AUROC 0.879), as `marc.eval_model` and the demo API do.
- English only; requests up to about 7k tokens were trained.

## Attribution

Base model `Qwen/Qwen3.5-0.8B` (Apache-2.0). Training data and its third-party sources (AgentToolDecisions-180K,
OpenAssistant oasst2, LocalLLaMA/typed-decisions train split): see the dataset card. Data
authors: gpt-oss-120b, DeepSeek-V4-Flash, GLM-5.3-Flash; graders: GLM-5.3-Flash, Mistral Large 3.

Team lead: @ivaavimusic
