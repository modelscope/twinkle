#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# Multi-modal FSDP2 + LoRA training (LaTeX OCR).

CUDA_VISIBLE_DEVICES=0,1 \
  torchrun --nproc_per_node=2 "$(dirname "$0")/fsdp2.py"
