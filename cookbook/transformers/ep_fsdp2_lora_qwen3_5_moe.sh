#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# EP + FSDP2 + LoRA training for Qwen3.5-MoE.

NPROC_PER_NODE=8

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  torchrun --nproc-per-node="${NPROC_PER_NODE}" \
  cookbook/transformers/ep_fsdp2_lora_qwen3_5_moe.py
