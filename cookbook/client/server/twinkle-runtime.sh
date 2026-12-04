#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/twinkle-runtime-common.sh"
megatron_examples="$script_dir/megatron"
if [[ ! -d "$megatron_examples" ]]; then
    megatron_examples=/twinkle/cookbook/client/server/megatron
fi
export FLA_TILELANG="${FLA_TILELANG:-0}"

start_worker() {
    : "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray head address (host:port)}"
    exec ray start --address="$RAY_ADDRESS" --block "$@"
}

start_head() {
    : "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray head address (host:port)}"
    : "${TWINKLE_SERVER_CONFIG:?Set TWINKLE_SERVER_CONFIG to the server YAML path}"
    python -m twinkle_server check-config --config "$TWINKLE_SERVER_CONFIG"

    local finished readiness_pid

    start_service ray start --head --block "$@"
    local readiness_index=${#pids[@]}
    start_service timeout "${TWINKLE_CLUSTER_START_TIMEOUT:-600}" python -u - <<'PYTHON'
import os
import time

import ray

expected_nodes = int(os.environ.get("TWINKLE_EXPECTED_RAY_NODES", "3"))
gpus_per_node = int(os.environ.get("TWINKLE_EXPECTED_GPUS_PER_NODE", "8"))
print(f"Waiting for {expected_nodes} Ray nodes with {gpus_per_node} GPUs each.")
address = os.environ["RAY_ADDRESS"]
epoch = os.environ.get("TWINKLE_RELEASE_EPOCH")
while True:
    try:
        # GCS can accept connections before the local Ray node registers.
        ray.init(address=address, log_to_driver=False)
        break
    except ConnectionError:
        time.sleep(2)
try:
    while True:
        resources = [node["Resources"] for node in ray.nodes() if node["Alive"]]
        counts = [res.get("GPU", 0) for res in resources]
        expected_ranks = set(range(expected_nodes))
        if epoch:
            ready_ranks = {rank for rank in expected_ranks
                           if any(f"twinkle-release-{epoch}-{rank}" in res for res in resources)}
        else:
            ready_ranks = expected_ranks
        if counts == [gpus_per_node] * expected_nodes and ready_ranks == expected_ranks:
            print(f"Ray ready: {expected_nodes} nodes, {sum(counts):g} GPUs.")
            break
        time.sleep(2)
finally:
    ray.shutdown()
PYTHON
    readiness_pid=$!
    if ! wait -n -p finished "${pids[@]}" || [[ "${finished:-}" != "$readiness_pid" ]]; then
        printf 'Ray cluster did not reach its expected capacity before startup.\n' >&2
        exit 1
    fi
    unset 'pids[readiness_index]' 'services[readiness_index]'

    start_service python -m twinkle_server launch --config "$TWINKLE_SERVER_CONFIG"
    wait_for_services
}

role=${1:-}
if [ "$#" -gt 0 ]; then
    shift
fi

case "$role" in
    spectrum-group)
        config="${1:-/dashscope/caches/application/runtime-config/twinkle-gpu.env}"
        if [[ -f "$config" || $# -gt 0 ]]; then
            load_config "$config"
        fi
        if [[ -n "${TWINKLE_RELEASE_SOURCE:-}" ]]; then
            # All ranks and their Ray workers import the same immutable checkout.
            export PYTHONPATH="$TWINKLE_RELEASE_SOURCE/src:$TWINKLE_RELEASE_SOURCE/twinkle_cs/server/src:$TWINKLE_RELEASE_SOURCE/twinkle_cs/client/src${PYTHONPATH:+:$PYTHONPATH}"
        fi
        : "${RANK_ID:?Spectrum must supply the rank}"
        : "${RANK_IP:?Spectrum must supply the private node IP}"
        : "${MASTER_ADDRESS:?Spectrum must supply the private head address}"
        : "${TWINKLE_RUNTIME_DIR:?Set a directory on the shared checkpoint mount}"
        : "${TWINKLE_REDIS_URL:?Set the private Redis URL}"
        : "${TWINKLE_REDIS_KEY_PREFIX:?Use the same prefix in the Grafana Runtime}"
        : "${TWINKLE_OTLP_ENDPOINT:?Set the private OTLP endpoint}"
        : "${TWINKLE_TELEMETRY_USER_ID_KEY:?Set the telemetry fingerprint key}"
        : "${TWINKLE_GATEWAY_API_KEY:?Set the validation client Bearer token}"
        shared_mount="${TWINKLE_SHARED_MOUNT:-/dashscope/caches/application}"
        if ! mountpoint -q -- "$shared_mount"; then
            printf 'Shared checkpoint volume is not mounted: %s\n' "$shared_mount" >&2
            exit 2
        fi
        case "$(realpath -m -- "$TWINKLE_RUNTIME_DIR")/" in
            "$(realpath -- "$shared_mount")/"*) ;;
            *) printf 'TWINKLE_RUNTIME_DIR must be on the shared mount.\n' >&2; exit 2 ;;
        esac
        export TWINKLE_DEFAULT_SAVE_DIR="$TWINKLE_RUNTIME_DIR/checkpoints"
        export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$shared_mount/.cache}"
        export CUDA_DEVICE_ORDER=PCI_BUS_ID
        mkdir -p -- "$TWINKLE_DEFAULT_SAVE_DIR" "$MODELSCOPE_CACHE"
        export RAY_ADDRESS="$MASTER_ADDRESS:6379"
        export TWINKLE_EXPECTED_RAY_NODES="${TWINKLE_EXPECTED_RAY_NODES:-3}" TWINKLE_EXPECTED_GPUS_PER_NODE=8
        export TWINKLE_SERVER_CONFIG="${TWINKLE_RELEASE_YAML:-${TWINKLE_SERVER_CONFIG:-$megatron_examples/server_config_h20_smoke.yaml}}"
        case "$TWINKLE_EXPECTED_RAY_NODES" in
            2|3) ;;
            *) printf 'spectrum-group requires two or three nodes.\n' >&2; exit 2 ;;
        esac
        case "$RANK_ID" in
            0) node=a ;;
            1) node=b ;;
            2) node=c ;;
            *) printf 'Unexpected Spectrum rank: %s\n' "$RANK_ID" >&2; exit 2 ;;
        esac
        if (( RANK_ID >= TWINKLE_EXPECTED_RAY_NODES )); then
            printf 'Spectrum rank %s is outside the expected group.\n' "$RANK_ID" >&2
            exit 2
        fi
        options=(--node-ip-address="$RANK_IP" "--labels=twinkle-node=$node" --disable-usage-stats)
        health_script="$megatron_examples/deployment/spectrum_health.py"
        if [[ -n "${TWINKLE_RELEASE_EPOCH:-}" ]]; then
            # The release supervisor owns the platform probe while the group is stopped.
            options+=(--resources="{\"twinkle-release-${TWINKLE_RELEASE_EPOCH}-${RANK_ID}\":1}")
        else
            start_service python "$health_script"
        fi
        if [[ "$node" == a ]]; then
            start_head --port=6379 --include-dashboard=false "${options[@]}"
        else
            timeout "${TWINKLE_CLUSTER_START_TIMEOUT:-600}" python "$health_script" --wait-for-head
            start_service ray start --address="$RAY_ADDRESS" --block "${options[@]}"
            wait_for_services
        fi
        ;;
    h20-a|h20-b|h20-c)
        : "${NODE_IP:?Set NODE_IP to the private IPv4 address of this node}"
        : "${TWINKLE_DEFAULT_SAVE_DIR:?Set the shared checkpoint directory}"
        if [ ! -d "$TWINKLE_DEFAULT_SAVE_DIR" ] || [ ! -w "$TWINKLE_DEFAULT_SAVE_DIR" ]; then
            printf 'Checkpoint directory must exist and be writable: %s\n' "$TWINKLE_DEFAULT_SAVE_DIR" >&2
            exit 1
        fi
        node=${role#h20-}
        options=(--node-ip-address="$NODE_IP" "--labels=twinkle-node=$node"
                 --disable-usage-stats)
        if [ "$node" = a ]; then
            export RAY_ADDRESS="$NODE_IP:6379"
            export TWINKLE_EXPECTED_RAY_NODES=3 TWINKLE_EXPECTED_GPUS_PER_NODE=8
            export TWINKLE_SERVER_CONFIG="${TWINKLE_SERVER_CONFIG:-$megatron_examples/server_config_h20_3x8.yaml}"
            start_head --port=6379 --dashboard-host=127.0.0.1 "${options[@]}" "$@"
        else
            start_worker "${options[@]}" "$@"
        fi
        ;;
    head)
        start_head "$@"
        ;;
    ray-head)
        exec ray start --head --block "$@"
        ;;
    ray-worker)
        start_worker "$@"
        ;;
    server)
        : "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray head address (host:port)}"
        exec python -m twinkle_server launch "$@"
        ;;
    *)
        printf 'Usage: twinkle-runtime {spectrum-group|h20-a|h20-b|h20-c|head|ray-head|ray-worker|server} [options]\n' >&2
        exit 2
        ;;
esac
