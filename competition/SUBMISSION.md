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
tower, recipe `marc/configs/sft_qwen35_0.8b_r3.yaml`, round 3) to choose services for software agents: one JSON decision that is a
single pick, a workflow DAG, abstain or clarify, under hard and soft constraints and real-world evidence, across REST,
MCP, x402, GraphQL, CLI and cloud services. The training data, `singularity-layer/MARC-train`, was generated for this
project (`marc/`): open-weight authors write scenarios around real catalog services, code checks every hard constraint
and DAG, and a blind grader from another model family must reach the same decision. The eval set,
`singularity-layer/MARC-eval-unseen`, uses only brands absent from training. Round 3 also trains on the
LocalLLaMA/typed-decisions train split (test split untouched and deduplicated against) and 2,788 more
AgentToolDecisions rows. Round 1 stays on the Hub at tag `round1`. The branch also merges Halo's
`competition` tip for the Qwen3.5 gated-delta backward fix on Hopper.

## Result

Exact decision match on MARC-eval-unseen (1,000 rows): 0.261 for Qwen/Qwen3.5-0.8B, 0.932 for
singularity-layer/Singularity-MARC-0.8B (round 3). Greedy decoding, max 1,024 new tokens, vLLM 0.32 in Halo's
vllm-0.32.0-1.3.0 image on 1x H200, same system prompt plus output-schema hint for both, eval seeds 0/1/2 (identical
MARC scores), training seed 42. Every point, base then trained:

- exact match: single 0.52 / 0.946, workflow 0.005 / 0.855, abstain 0.0 / 0.953, clarify 0.0 / 0.967
- hard-constraint violation rate: 0.423 / 0.015
- abstain precision 0.0 / 0.953, recall 0.0 / 0.953; clarify precision 0.0 / 1.0, recall 0.0 / 0.967
- candidate-order consistency, seeds 0/1/2: 0.287, 0.317, 0.353 / 0.94, 0.943, 0.923
- confidence ECE, stated confidence 0.565 / 0.108 (Brier 0.5479 / 0.0808); decision-token probability 0.1224 / 0.0234
- valid workflow rate 0.01 / 0.89; typed-decision accuracy 0.364 / 0.961
- LocalLLaMA/typed-decisions all/test accuracy: 0.415 / 0.7595, trained on its train split (Laya's own model that
  also trained on it publishes 0.766)
- general check: ARC-Challenge 0.6203 / 0.6672; MMLU 1,000-question samples, seeds 0/1/2: 0.454, 0.481, 0.442 /
  0.466, 0.534, 0.429
- 49 fresh real posted questions (Ask HN, Software Recommendations Stack Exchange; key from two models of different
  families, not people; `marc/reports/holdout_r5/`): decision mode 0.51 / 0.694, single pick (28 rows) 0.179 / 0.393,
  rows fully right 0.102 / 0.49

Against hosted models on exactly the rows each one saw (same prompt and scorer, temperature 0, rescored from saved
outputs: `marc/headline_report.py`, `marc/reports/frontier/headline.json`), typed accuracy / exact match, other model
then MARC:

- GPT-6.1-Terra, 120 rows: 0.783 / 0.767 vs 0.983 / 0.958
- Qwen3.8-27B, all 1,000 rows: 0.881 / 0.871 vs 0.961 / 0.932
- 150-row stratified sample, MARC 0.953 / 0.907: Gemini 3.8 Flash 0.98 / 0.953 and Claude Sonnet 5.5 0.967 / 0.94
  (both above MARC), Mistral Large 4 0.94 / 0.92, DeepSeek V4 Pro 0813 0.927 / 0.913, Claude Haiku 5.5 0.907 / 0.887
- on those 150 rows MARC breaks a hard constraint in 0.02 of answers (best frontier model 0.0); it costs $0.042 per
  1,000 decisions on one H200 (cheapest frontier model $0.98) and takes 0.46 s per decision (fastest 4.2 s)

Round 1 vs final (round 3), same rows and seeds: better on exact match (0.926 to 0.932), workflow (0.82 to 0.855), abstain
(0.90 to 0.953), valid workflow (0.85 to 0.89), violations (2.3% to 1.5%), ARC, MMLU and typed-decisions; slightly
lower on single picks (0.962 to 0.946), the held-out dev split (0.943 to 0.927), candidate-order consistency (mean
0.948 to 0.936), abstain precision (0.978 to 0.953), clarify (0.973 to 0.967) and valid JSON (0.997 to 0.995).
Token-probability ECE is unchanged (0.0233 / 0.0234). Full table: `marc/reports/round3/gate.json`. Rounds 4 to 7
and weight averages of rounds 3 and 4 and of rounds 3 and 7 were judged against round 3 with no tolerance and rejected
(`marc/reports/round4/` to `round7/`, `blend/`, `blend_r3r7/`); round 7, which added 1,215 real posted asks, did better
on real asks but worse on exact match, workflow and the 49-row holdout. Training has stopped.

Speed (round 3, 100 fixed eval rows, `marc/reports/speed/`): 0.46 s per decision and 32.8 decisions/s batched on
one H200 ($0.042 per 1,000 decisions; hosted frontier models take 4 to 11 s); 0.67 s on an A100, 1.2 s on an A10G, 3.1 s on a T4; 7 s with MLX 4-bit on a 16 GB
Apple M4 Mac (3.1 GB memory); over 2 minutes on an 8-vCPU CPU.

## How to reproduce

```bash
python3 -m marc.eval_model --backend vllm --model singularity-layer/Singularity-MARC-0.8B --schema-hint --seed 0 --output /tmp/marc-eval/report.json
```

Run it in Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) from the root of this checkout, with
`--model Qwen/Qwen3.5-0.8B` for the base. One H200, about 2 minutes per model. `--backend hf` runs the same scoring in
the Halo training image through Halo's loader, much slower. Retraining: `python scripts/training/sft.py
marc/configs/sft_qwen35_0.8b_r3.yaml --output_dir=/tmp/marc-sft` in the Halo training image, one H200, 43 minutes of
training.

## What it builds on

Halo and its `competition` branch. Base model Qwen/Qwen3.5-0.8B. Third-party data inside MARC-train:
MaziyarPanahi/AgentToolDecisions-180K (5,788 warm-up rows, 3,000 + 2,788, CC BY 4.0; upstream NVIDIA When2Call and
Nemotron-SFT-Agentic-v2), OpenAssistant/oasst2 (1,773 general rows, Apache-2.0) and the LocalLLaMA/typed-decisions
train split (5,860 rows, Apache-2.0); see
`marc/THIRD_PARTY_NOTICES.md`. The same entries are in `builds_on`.

## Limits

The eval comes from the same generation pipeline as the training data (different brands, no exact or near
duplicates), and rows were kept only when a blind grader agreed, which favours clear-cut cases. Stated confidence is
less calibrated than its accuracy; the decision-token probability is the calibrated signal. On the 49 fresh real
questions Cloudflare clef-flash gets the mode right more often (0.735) and ties the pick, and every large and frontier
model tested gets more rows fully right (0.653 to 0.898 against 0.49, `marc/reports/frontier/`); MARC's main miss is
picking a service when nothing meets the poster's limits (7 of 20). One row there is 2 points. Only SFT was run
(rounds 2 and 4 to 7 and the weight averages were dropped); no GRPO and no joint decision head. English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ivaavimusic, 2026-12-02
