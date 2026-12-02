#!/usr/bin/env bash
# End-to-end reproducible MARC training & ablation runner inside the Halo 1.3.0 container.
set -euo pipefail

SEED=${SEED:-42}

echo "[1/4] Generating MARC train & unseen evaluation datasets..."
PYTHONPATH=. python3 -m marc.dataset_synth --catalog data/catalog/enriched_catalog.jsonl --out-dir data/marc --seed "$SEED"

echo "[2/4] Control ablation: Stage-2 Joint Head directly on unmodified Qwen/Qwen3.5-0.8B..."
PYTHONPATH=. python3 scripts/training/marc_joint_decision.py \
  --model Qwen/Qwen3.5-0.8B \
  --train-file data/marc/train.jsonl \
  --eval-file data/marc/eval_unseen.jsonl \
  --output-dir checkpoints/ablation-direct-joint-head \
  --seed "$SEED"
PYTHONPATH=. python3 -m marc.eval_suite --eval-file data/marc/eval_unseen.jsonl --preds-file checkpoints/ablation-direct-joint-head/eval_predictions.jsonl

echo "[3/4] Stage 1 Halo SFT on Qwen/Qwen3.5-0.8B (text-only)..."
python3 scripts/training/sft.py marc/configs/sft_qwen35_0.8b.yaml --seed "$SEED"
python3 scripts/after_training/merge_peft_adapters.py \
  --base_model Qwen/Qwen3.5-0.8B \
  --adapter_path checkpoints/marc-stage1-sft-qwen35-0.8b \
  --output_dir checkpoints/marc-stage1-sft-qwen35-0.8b-merged

echo "[4/4] Stage 2 Halo System-1 Joint Head on Stage-1 aligned backbone..."
PYTHONPATH=. python3 scripts/training/marc_joint_decision.py \
  --model checkpoints/marc-stage1-sft-qwen35-0.8b-merged \
  --train-file data/marc/train.jsonl \
  --eval-file data/marc/eval_unseen.jsonl \
  --output-dir checkpoints/marc-full-joint-head \
  --seed "$SEED"
PYTHONPATH=. python3 -m marc.eval_suite --eval-file data/marc/eval_unseen.jsonl --preds-file checkpoints/marc-full-joint-head/eval_predictions.jsonl
