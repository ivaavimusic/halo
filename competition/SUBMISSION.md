# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-0.8B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: baseten, firecrawl, nebius, white-circle, lovable, modal, openrouter
- Team lead: @ivaavimusic
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen/Qwen3.5-0.8B is post-trained with Halo's own SFT script (`scripts/training/sft.py`, full fine-tune of the text
tower, recipe `marc/configs/sft_qwen35_0.8b.yaml`) to choose services for software agents: one JSON decision that is a
single pick, a workflow DAG, abstain or clarify, under hard and soft constraints and real-world evidence, across REST,
MCP, x402, GraphQL, CLI and cloud services. The training data, `singularity-layer/MARC-train`, was generated for this
project (`marc/`): open-weight authors write scenarios around real catalog services, code checks every hard constraint
and DAG, and a blind grader from another model family must reach the same decision. The eval set,
`singularity-layer/MARC-eval-unseen`, uses only brands absent from training. The branch also merges Halo's
`competition` tip for the Qwen3.5 gated-delta backward fix on Hopper.

## Result

Exact decision match on MARC-eval-unseen (1,000 rows): 0.261 for Qwen/Qwen3.5-0.8B, 0.926 for
singularity-layer/Singularity-MARC-0.8B. Greedy decoding, max 1,024 new tokens, vLLM 0.32 in Halo's
vllm-0.32.0-1.3.0 image on 1x H200, same system prompt plus output-schema hint for both, eval seeds 0/1/2 (identical
MARC scores), training seed 42. Every point, base then trained:

- exact match: single 0.52 / 0.962, workflow 0.005 / 0.82, abstain 0.0 / 0.9, clarify 0.0 / 0.973
- hard-constraint violation rate: 0.423 / 0.023
- abstain precision 0.0 / 0.98, recall 0.0 / 0.9; clarify precision 0.0 / 1.0, recall 0.0 / 0.973
- candidate-order consistency, seeds 0/1/2: 0.287, 0.317, 0.353 / 0.953, 0.953, 0.937
- confidence ECE, stated confidence 0.565 / 0.1082 (Brier 0.5479 / 0.0859); decision-token probability 0.1224 / 0.0233
- valid workflow rate 0.01 / 0.85; typed-decision accuracy 0.364 / 0.96
- out of domain, LocalLLaMA/typed-decisions all/test accuracy: 0.415 / 0.397 (lower than the base)
- general check: ARC-Challenge 0.6203 / 0.6604; MMLU 1,000-question samples, seeds 0/1/2: 0.454, 0.481, 0.442 /
  0.458, 0.519, 0.426

## How to reproduce

```bash
python -m marc.eval_model --backend vllm --model singularity-layer/Singularity-MARC-0.8B --schema-hint --seed 0 --output /tmp/marc-eval/report.json
```

Run it in Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) from the root of this checkout, with
`--model Qwen/Qwen3.5-0.8B` for the base. One H200, about 2 minutes per model. `--backend hf` runs the same scoring in
the Halo training image through Halo's loader, much slower. Retraining: `python scripts/training/sft.py
marc/configs/sft_qwen35_0.8b.yaml --output_dir=/tmp/marc-sft` in the Halo training image, one H200, 38.5 minutes of
training.

## What it builds on

Halo and its `competition` branch. Base model Qwen/Qwen3.5-0.8B. Third-party data inside MARC-train:
MaziyarPanahi/AgentToolDecisions-180K (3,000 warm-up rows, CC BY 4.0; upstream NVIDIA When2Call and
Nemotron-SFT-Agentic-v2) and OpenAssistant/oasst2 (1,773 general rows, Apache-2.0); see
`marc/THIRD_PARTY_NOTICES.md`. The same entries are in `builds_on`.

## Limits

The eval comes from the same generation pipeline as the training data (different brands, no exact or near
duplicates), and rows were kept only when a blind grader agreed, which favours clear-cut cases. Stated confidence is
less calibrated than its accuracy; the decision-token probability is the calibrated signal. Out of domain (Laya's
typed-decisions benchmark) it scores below its base model. Only SFT was run: a second round that trained workflow and
abstain rows twice scored lower and was not kept; no GRPO and no joint decision head. English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ivaavimusic, 2026-12-02
