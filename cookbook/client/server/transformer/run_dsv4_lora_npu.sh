#!/usr/bin/env bash
# Run from an Ascend environment with torch_npu, Ray and twinkle-server installed.
set -euo pipefail

config_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
config="$config_dir/server_config_dsv4_lora.yaml"
export DSV4_NPUS="${DSV4_NPUS:-4}"
python -m twinkle_server check-config -c "$config"

# Use the caller's cluster when specified, or reuse the local head when available.
if [[ -z "${RAY_ADDRESS:-}" ]]; then
    if ! ray status >/dev/null 2>&1; then
        ray start --head --port=6379 --resources="{\"NPU\":$DSV4_NPUS}" --disable-usage-stats
    fi
    export RAY_ADDRESS=auto
fi

exec python -m twinkle_server launch -c "$config"
