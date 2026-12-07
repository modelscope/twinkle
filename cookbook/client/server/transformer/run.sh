#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="$script_dir/server_config.yaml"
twinkle-server check-config -c "$config"

source "$script_dir/../twinkle-runtime-common.sh"
export RAY_ADDRESS=127.0.0.1:6379

wait_for_ray_nodes() {
    local probe_index=${#pids[@]}
    local probe_pid pid
    start_service timeout -k 2 120 python - "$1" <<'PY'
import os
import sys
import time

import ray

expected = int(sys.argv[1])

while True:
    try:
        ray.init(address=os.environ['RAY_ADDRESS'], log_to_driver=False)
        break
    except ConnectionError:
        time.sleep(1)

try:
    while sum(node['Alive'] for node in ray.nodes()) < expected:
        time.sleep(1)
finally:
    ray.shutdown()
PY
    probe_pid=$!
    while kill -0 "$probe_pid" 2>/dev/null; do
        for pid in "${pids[@]:0:$probe_index}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                printf 'Ray launcher %s exited during startup.\n' "$pid" >&2
                wait "$pid" || return "$?"
                return 1
            fi
        done
        sleep 1
    done
    wait "$probe_pid"
    unset "pids[$probe_index]" "services[$probe_index]"
}

CUDA_VISIBLE_DEVICES=0,1,2,3 start_service ray start --head --block --port=6379 --num-gpus=4 \
    --disable-usage-stats --include-dashboard=false
wait_for_ray_nodes 1
CUDA_VISIBLE_DEVICES=4,5,6,7 start_service ray start --address="$RAY_ADDRESS" --block --num-gpus=4
wait_for_ray_nodes 2
CUDA_VISIBLE_DEVICES='' start_service ray start --address="$RAY_ADDRESS" --block --num-gpus=0
wait_for_ray_nodes 3

start_service twinkle-server launch -c "$config"
wait "$!"
