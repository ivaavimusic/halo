#!/usr/bin/env bash
# MARC end to end on one H200, from the root of this checkout. The data is already public on the Hub
# (singularity-layer/MARC-train, singularity-layer/MARC-eval-unseen); marc/ holds the code that generated it.
#   1. train, in the Halo training image (public.ecr.aws/whitecircle/halo:hopper-1.3.0)
#   2. score base and trained, in Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0)
set -euo pipefail
STEP=${1:?usage: bash marc/run_marc_pipeline.sh train|eval [checkpoint]}
OUT=${OUT:-/tmp/marc}
case "$STEP" in
  train)
    python scripts/training/sft.py marc/configs/sft_qwen35_0.8b.yaml --output_dir="$OUT/sft" ;;
  eval)
    CK=${2:-singularity-layer/Singularity-MARC-0.8B}
    for s in 0 1 2; do
      python -m marc.eval_model --backend vllm --model Qwen/Qwen3.5-0.8B --schema-hint --seed "$s" --output "$OUT/eval/base_s$s.json"
      python -m marc.eval_model --backend vllm --model "$CK" --schema-hint --seed "$s" --output "$OUT/eval/trained_s$s.json"
    done ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
