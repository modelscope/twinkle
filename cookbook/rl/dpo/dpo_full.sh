#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# DPO Full-Parameter Training via Ray.
# Uses separate policy and reference model GPU groups.

python "$(dirname "$0")/dpo_full.py"
