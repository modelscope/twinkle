#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${repo_root}"

: "${MODEL_ID:=ms://Qwen/Qwen3.5-4B}"
: "${OUTPUT_DIR:=output/step_return_multiturn}"
: "${STEP_RETURN_DATASET_ID:=cookbook/rl/async_rl/step_return/train_smoke.jsonl}"
: "${RAY_ADDRESS:=127.0.0.1:6379}"
: "${RAY_NUM_GPUS:=2}"
export MODEL_ID OUTPUT_DIR STEP_RETURN_DATASET_ID RAY_ADDRESS

export PYTHONPATH="${repo_root}/src:${repo_root}:${PYTHONPATH:-}"

if ! command -v ray >/dev/null 2>&1; then
  echo "未找到 ray。请先安装 async-rl 依赖，或激活已有 Ray/vLLM 环境。" >&2
  exit 1
fi
if ! ray status --address="${RAY_ADDRESS}" >/dev/null 2>&1; then
  ray start \
    --head \
    --num-gpus="${RAY_NUM_GPUS}" \
    --include-dashboard=false \
    --disable-usage-stats
fi

exec python cookbook/rl/async_rl/async_multi_lora_grpo.py \
  --config cookbook/rl/async_rl/step_return/step_return.yaml
