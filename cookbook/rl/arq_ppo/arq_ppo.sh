#!/usr/bin/env bash
set -euo pipefail

export ARQ_DEVICE_TYPE="${ARQ_DEVICE_TYPE:-NPU}"
export ARQ_MODEL_ID="${ARQ_MODEL_ID:-ms://Qwen/Qwen3.5-0.8B}"
export ARQ_POLICY_DEVICES="${ARQ_POLICY_DEVICES:-1}"
export ARQ_SAMPLER_DEVICES="${ARQ_SAMPLER_DEVICES:-1}"
export ARQ_BATCH_PROMPTS="${ARQ_BATCH_PROMPTS:-4}"
export ARQ_MAX_TURNS="${ARQ_MAX_TURNS:-8}"
export ARQ_MAX_STEPS="${ARQ_MAX_STEPS:-50}"

python cookbook/rl/arq_ppo/arq_ppo.py
