#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# `deepseek-ai/DeepSeek-V4-Flash` uses mixed FP4/FP8 weights.
# Convert the checkpoint before training by following:
# https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseekv4/README.md#%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E5%87%86%E5%A4%87

# Multi-node networking config — adjust to your cluster setup.
export GLOO_SOCKET_IFNAME="eth0"
export HCCL_SOCKET_IFNAME="eth0"
export HCCL_EXEC_TIMEOUT=0
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_IF_BASE_PORT=20000

NNODES=4
MASTER_ADDR=node0
MASTER_PORT=29500
NPROC_PER_NODE=16

torchrun --nnodes=$NNODES --node_rank=${NODE_RANK:?"NODE_RANK must be set"} \
  --nproc_per_node=$NPROC_PER_NODE \
  --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
  cookbook/transformers/ep_fsdp2_lora_deepseek_v4.py

#  NODE_RANK=0 bash ep_fsdp2_lora_deepseek_v4_multinode.sh
#  NODE_RANK=1 bash ep_fsdp2_lora_deepseek_v4_multinode.sh
#  NODE_RANK=2 bash ep_fsdp2_lora_deepseek_v4_multinode.sh
#  NODE_RANK=3 bash ep_fsdp2_lora_deepseek_v4_multinode.sh
