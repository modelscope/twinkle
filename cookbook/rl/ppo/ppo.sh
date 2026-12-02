#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# Standard PPO on GSM8K via Ray.
# Transformers/Accelerate-FSDP: 4 policy + 4 full-parameter critic + 4 sampler GPUs.

python "$(dirname "$0")/ppo.py"
