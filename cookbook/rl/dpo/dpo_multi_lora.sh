#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# DPO MultiLoRA Training via Ray (Megatron backend).
# Uses base model (disable_lora=True) as reference model.

python "$(dirname "$0")/dpo_multi_lora.py"
