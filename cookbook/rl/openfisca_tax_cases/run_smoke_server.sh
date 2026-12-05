#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_ROOT="${TASK_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
TWINKLE_SOURCE_ROOT="${TWINKLE_SOURCE_ROOT:-$TASK_ROOT}"
PYTHON="${PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:-${TWINKLE_LOCAL_MODEL_PATH:-}}"
SERVER_CONFIG="${SERVER_CONFIG:-$SCRIPT_DIR/server_config_smoke.yaml}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
ATB_HOME_PATH="${ATB_HOME_PATH:-/usr/local/Ascend/nnal/atb/9.1.0/atb/cxx_abi_1}"
EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH:-}"
VLLM_SOURCE="${VLLM_SOURCE:-}"
VLLM_ASCEND_SOURCE="${VLLM_ASCEND_SOURCE:-}"

if [[ -z "$MODEL_PATH" ]]; then
  echo "MODEL_PATH or TWINKLE_LOCAL_MODEL_PATH is required" >&2
  exit 2
fi

if [[ -f "$CANN_ENV" ]]; then
  # shellcheck disable=SC1090
  set +u
  source "$CANN_ENV"
  set -u
fi

if [[ -d "$ATB_HOME_PATH/lib" ]]; then
  export ATB_HOME_PATH
  export LD_LIBRARY_PATH="$ATB_HOME_PATH/lib:${LD_LIBRARY_PATH:-}"
fi

paths=(
  "$EXTRA_PYTHONPATH"
  "$TASK_ROOT"
  "$TWINKLE_SOURCE_ROOT/src"
  "$TWINKLE_SOURCE_ROOT/twinkle_cs/client/src"
  "$TWINKLE_SOURCE_ROOT/twinkle_cs/server/src"
  "$VLLM_SOURCE"
  "$VLLM_ASCEND_SOURCE"
  "${PYTHONPATH:-}"
)
joined=""
for path in "${paths[@]}"; do
  if [[ -n "$path" ]]; then
    joined="${joined:+$joined:}$path"
  fi
done
export PYTHONPATH="$joined"

export TWINKLE_LOCAL_MODEL_PATH="$MODEL_PATH"
export TWINKLE_DEFAULT_SAVE_DIR="${TWINKLE_DEFAULT_SAVE_DIR:-$TASK_ROOT/server-output}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export RAY_ADDRESS="${RAY_ADDRESS:-local}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/twinkle-openfisca-ray}"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="${RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export VLLM_VERSION="${VLLM_VERSION:-0.34.0}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export VLLM_USE_MODELSCOPE="${VLLM_USE_MODELSCOPE:-True}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,pinned_mem_register:True}"

exec "$PYTHON" -m twinkle_server launch \
  --namespace "${TWINKLE_RAY_NAMESPACE:-openfisca-tax-cases}" \
  -c "$SERVER_CONFIG"
