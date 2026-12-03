#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GRPO Short Math MultiLoRA on GSM8K via Ray.
# Uses MultiLoraMegatronModel with filesystem-based LoRA sync to vLLM.
# Model: Qwen3.6-35B-A3B (MoE) with tp=2, ep=2, pp=2.

python "$(dirname "$0")/short_math_grpo_multi_lora.py"
