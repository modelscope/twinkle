#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GRPO Multimodal training on OlympiadBench via Ray.
# Supports multimodal math/physics problems (Chinese CEE).

python "$(dirname "$0")/grpo_mm.py"
