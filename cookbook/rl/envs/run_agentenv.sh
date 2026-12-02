#!/bin/sh
set -eu

# Edit the training configuration in the Python recipe.
cd "$(dirname "$0")"

export CODE_RL_BACKEND=agentenv
# LOCAL AgentENV instance or:
# ssh -N -L 8000:127.0.0.1:8000 root@xx.xx.xx.xx
# if you can connect the agent env server by ssh
export AENV_API_URL="${AENV_API_URL:-http://127.0.0.1:8000}"
export AENV_TEMPLATE="${AENV_TEMPLATE:-twinkle-code}"
# Sandbox lifetime; must outlast one episode plus the test replay.
export SANDBOX_TIMEOUT="${SANDBOX_TIMEOUT:-600}"
# Per-command timeout inside the sandbox.
export AENV_COMMAND_TIMEOUT="${AENV_COMMAND_TIMEOUT:-60}"
# Max tool-calling turns per episode.
export MAX_TURNS="${MAX_TURNS:-6}"
# Concurrent reset/score calls issued from the driver.
export ENV_CONCURRENCY="${ENV_CONCURRENCY:-16}"


echo "Backend: agentenv | api: $AENV_API_URL | template: $AENV_TEMPLATE"
python train.py
