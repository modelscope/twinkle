#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

python "$(dirname "$0")/short_math_grpo_routing_replay.py"
