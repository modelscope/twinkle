#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.

# End-to-end GSM8K GRPO with complete-group admission and bounded resampling.
# Set MAX_STEPS and device counts in the Python recipe for a smoke test.

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd)
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

python "$SCRIPT_DIR/group_admission.py"
