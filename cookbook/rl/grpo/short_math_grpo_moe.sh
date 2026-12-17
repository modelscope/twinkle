#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GRPO Short Math MoE on GSM8K via Ray.
# Uses Megatron MoE model with TP+EP+PP parallelism.

python "$(dirname "$0")/short_math_grpo_moe.py"
