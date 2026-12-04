#!/usr/bin/env bash
# Run from an Ascend environment with torch_npu, Ray and twinkle-server installed.
set -euo pipefail

config_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
config="$config_dir/server_config_dsv4_lora.yaml"
twinkle-server check-config -c "$config"

# Use the caller's cluster when specified, or reuse the local head when available.
if [[ -z "${RAY_ADDRESS:-}" ]]; then
    if ! ray status >/dev/null 2>&1; then
        export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
        ray start --head --port=6379 --resources='{"NPU":8}' --disable-usage-stats
    fi
    export RAY_ADDRESS=auto
fi

exec twinkle-server launch -c "$config"
