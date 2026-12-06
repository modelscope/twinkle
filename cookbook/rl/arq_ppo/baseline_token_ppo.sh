#!/usr/bin/env bash
set -euo pipefail

# Token-level PPO control: one policy NPU plus one full-parameter critic NPU.
export ARQ_DEVICE_TYPE="${ARQ_DEVICE_TYPE:-NPU}"
export ARQ_MODEL_ID="${ARQ_MODEL_ID:-ms://Qwen/Qwen3-0.6B}"
export ARQ_POLICY_DEVICES="${ARQ_POLICY_DEVICES:-1}"
export ARQ_BATCH_PROMPTS="${ARQ_BATCH_PROMPTS:-4}"
export ARQ_MAX_TURNS="${ARQ_MAX_TURNS:-8}"
export ARQ_MAX_NEW_TOKENS="${ARQ_MAX_NEW_TOKENS:-96}"
export ARQ_MAX_LENGTH="${ARQ_MAX_LENGTH:-2048}"
export ARQ_MAX_STEPS="${ARQ_MAX_STEPS:-50}"
export ARQ_MICRO_BATCH_SIZE="${ARQ_MICRO_BATCH_SIZE:-1}"
export ARQ_PPO_EPOCHS="${ARQ_PPO_EPOCHS:-2}"
export ARQ_SEED="${ARQ_SEED:-42}"
export ARQ_EVAL_SIZE="${ARQ_EVAL_SIZE:-16}"
export ARQ_EVAL_SEED="${ARQ_EVAL_SEED:-20261206}"
export ARQ_TOKEN_PPO_METRICS_PATH="${ARQ_TOKEN_PPO_METRICS_PATH:-arq-token-ppo-metrics.jsonl}"

PYTHON_BIN="${PYTHON_BIN:-python}"
exec "${PYTHON_BIN}" "$(dirname "$0")/baseline_token_ppo.py"
