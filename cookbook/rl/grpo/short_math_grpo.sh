#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GRPO Short Math Reasoning on GSM8K via Ray.
# Uses short reasoning format: shorter thinking gets higher brevity reward.

python "$(dirname "$0")/short_math_grpo.py"
