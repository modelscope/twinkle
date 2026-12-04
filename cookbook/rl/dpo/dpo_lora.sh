#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# DPO LoRA Training via Ray (single GPU group).
# Uses base model (disable_lora=True) as reference model.

python "$(dirname "$0")/dpo_lora.py"
