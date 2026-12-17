#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# GKD On-Policy Multimodal Distillation via Ray.
# Student generates on-policy, teacher provides top-k prompt logprobs,
# student trains to match teacher's distribution.

python "$(dirname "$0")/gkd_on_policy.py"
