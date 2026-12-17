#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GKD Off-Policy Distillation via Ray.
# Teacher vLLM computes prompt logprobs on existing dataset responses.
# Student Megatron model learns to match teacher's token distribution.

python "$(dirname "$0")/gkd_off_policy.py"
