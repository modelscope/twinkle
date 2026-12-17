#!/bin/sh
# Train from an allocation generated with GENERATE_ALLOCATION_ONLY = True in the Python recipe.

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  torchrun --nproc_per_node=4 "$(dirname "$0")/spectral_hybrid_lora.py"
