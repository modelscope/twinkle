#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# FSDP + Sequence Parallelism training.
# To enable Transformers sequence parallelism, set ULYSSES_SIZE > 1 in sp_fsdp_dense.py.

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  torchrun --nproc_per_node=4 "$(dirname "$0")/sp_fsdp_dense.py"
