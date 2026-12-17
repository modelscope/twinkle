#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# Sampling-distribution replay example.
python "$(dirname "$0")/grpo_sampling_replay.py"
