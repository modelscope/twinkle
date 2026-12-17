#!/usr/bin/env bash
# Offline LoRA export for vLLM-Ascend is documented in deepseek_weight_convert.md.
# Run once on the head of a four-node Ray cluster (16 Ascend NPUs per node).
# To test a restart, use the same mode and shared output root for both invocations:
#   bash cookbook/rl/grpo/deepseek_v4_grpo.sh colocate --steps 10
#   bash cookbook/rl/grpo/deepseek_v4_grpo.sh colocate --resume "$OUTPUT_ROOT/colocate/step-10"
# The resumed run starts sampling at step 11 and finishes at step 100.
set -euo pipefail

case "${1:-}" in
    standalone)
        rollout_utilization=0.70
        ;;
    colocate)
        rollout_utilization=0.65
        export TWINKLE_VLLM_BUCKET_SIZE_MB="${TWINKLE_VLLM_BUCKET_SIZE_MB:-256}"
        ;;
    *)
        echo "Usage: bash $0 {standalone|colocate} [extra cookbook arguments]" >&2
        exit 2
        ;;
esac
mode=$1
shift
: "${MODEL_DIR:?Set MODEL_DIR to the shared full BF16 DeepSeek-V4 checkpoint directory}"
: "${DATASET_PATH:?Set DATASET_PATH to your local DAPO-Math-17k parquet or JSONL file}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
output_root="${OUTPUT_ROOT:-/highcode/shared_data/dsv4-grpo-dapo-runs}"

exec python "$(dirname "$0")/deepseek_v4_ascend.py" \
    --mode "$mode" --model-dir "$MODEL_DIR" --dataset-format dapo-math --dataset-path "$DATASET_PATH" \
    --npus 64 --npus-per-node 16 --actor-ep 32 \
    --tp 8 --pp 1 --rollout-dp 2 --rollout-memory-utilization "$rollout_utilization" \
    --steps 100 --save-every 10 --prompts-per-step 16 --group-size 4 --max-prompt-tokens 4096 --max-new-tokens 2048 \
    --tensorboard --output-dir "$output_root/$mode" "$@"
