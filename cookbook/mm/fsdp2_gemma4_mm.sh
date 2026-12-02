#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# Multi-modal FSDP2 + LoRA training for Gemma4 (LaTeX OCR).

CUDA_VISIBLE_DEVICES=0,1 \
  torchrun --nnodes=1 --nproc_per_node=2 "$(dirname "$0")/fsdp2_gemma4_mm.py"
