#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GRPO training on GSM8K via Ray.
# Model + vLLM sampler on separate GPU groups.

python "$(dirname "$0")/grpo.py"
