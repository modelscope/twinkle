#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../../../../.."
revision=$(git rev-parse HEAD)
registry=${REGISTRY:-openmind-registry.cn-hangzhou.cr.aliyuncs.com}
image="$registry/openmind/modelscope:twinkle-h20-group-${revision:0:12}"
candidate="$image-candidate"
mode=${1:-build}
case "$mode" in
    build|--verify|--verify-full) ;;
    *) echo 'Usage: build-and-push-gpu-image.sh [--verify | --verify-full]' >&2; exit 2 ;;
esac
build_args=(--platform linux/amd64 --progress=plain)
if [[ $mode == build ]]; then
    : "${VLLM_VERSION:?Set VLLM_VERSION to an official release with native Qwen4 support for this CUDA stack}"
    build_args+=(--build-arg "VLLM_VERSION=$VLLM_VERSION")
fi
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    build_args+=(--build-arg "PIP_INDEX_URL=$PIP_INDEX_URL")
fi

sudo -v
sudo docker login "$registry"
model_cache=${MODELSCOPE_CACHE:-$HOME/.cache/modelscope}
mkdir -p -- "$model_cache"
mount_cache="type=bind,src=$(cd -- "$model_cache" && pwd),dst=/model-cache"
test_script=/twinkle/cookbook/client/server/megatron/deployment/verify-qwen4-training.py
if [[ $mode != build ]]; then
    sudo docker pull "$candidate"
    id=$(sudo docker image inspect --format '{{.Id}}' "$candidate")
    source_revision=$(sudo docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$id")
    [[ $source_revision == "$revision" ]] || { echo 'Candidate revision mismatch' >&2; exit 1; }
    devices=0,1
    limit=60m
    if [[ $mode == --verify-full ]]; then devices=0,1,2,3; limit=3h; fi
    sudo docker run --rm --init --platform linux/amd64 --gpus "\"device=${QWEN4_GPU_DEVICES:-$devices}\"" \
        --shm-size=16g --mount "$mount_cache" -e MODELSCOPE_CACHE=/model-cache \
        -e TWINKLE_DEFAULT_SAVE_DIR=/tmp/qwen4-checkpoints \
        --entrypoint timeout "$id" --kill-after=30s "$limit" python -u "$test_script" "$mode"
    sudo docker tag "$id" "$image"
    sudo docker push "$image"
    printf '\nPublished GPU-verified image\n%s\n' "$image"
    exit 0
fi

printf 'Building %s from Git commit %s\n' "$candidate" "$revision"
git archive "$revision" -- .dockerignore Dockerfile pyproject.toml VERSION README.md LICENSE src twinkle_cs/server twinkle_cs/client cookbook | \
    sudo env DOCKER_BUILDKIT=1 docker build "${build_args[@]}" \
    --label "org.opencontainers.image.revision=$revision" -t "$candidate" -

sudo docker run --rm -i --platform linux/amd64 -e "VLLM_VERSION=$VLLM_VERSION" \
    --entrypoint python "$candidate" - <<'PYTHON'
import json
from importlib import metadata
import os
import re
import subprocess
import sys

expected = {
    'modelscope': '1.40.3',
    'torch': '2.14.0',
    'vllm': os.environ['VLLM_VERSION'],
    'megatron-core': '0.20.0',
    'mcore-bridge': '1.7.0',
    'sentence-transformers': '6.3.0',
}
for name in (*expected, 'ray', 'transformer-engine', 'twinkle-kit', 'ms-swift',
             'twinkle-server', 'twinkle-client', 'transformers', 'peft', 'tilelang', 'apache-tvm-ffi'):
    version = metadata.version(name)
    print(f'{name}=={version}', flush=True)
    if name in expected and version.split('+', 1)[0] != expected[name]:
        raise SystemExit(f'Expected {name}=={expected[name]}, got {version}')

swift = metadata.distribution('ms-swift')
origin = json.loads(swift.read_text('direct_url.json') or '{}')
commit = 'e1ac89d24f47cb8fd73a7245dd79df0959aec284'
if origin.get('url') != f'https://codeload.github.com/modelscope/ms-swift/tar.gz/{commit}':
    raise SystemExit('The installed Swift revision does not match the runtime pin.')
print(f'ms-swift revision {commit}', flush=True)
from ray import serve  # noqa: F401
from twinkle_server.launcher import launch_server  # noqa: F401
from twinkle_client import init_tinker_client  # noqa: F401
from sentence_transformers import SentenceTransformer  # noqa: F401
from swift.dev import template_contract  # noqa: F401
from swift.dev.model.multi_lora_sentence_transformer_model import MultiLoraSentenceTransformerModel  # noqa: F401
check = subprocess.run(
    [sys.executable, '-m', 'pip', 'check'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
)
print(check.stdout, end='', flush=True)
if check.returncode:
    known = re.compile(
        r'(?:gradio 5\.32\.1 has requirement (?:pillow|pydantic|starlette)[^,]*.*, but you have .*'
        r'|decord 0\.6\.0 is not supported on this platform)'
    )
    issues = check.stdout.splitlines()
    if check.returncode != 1 or not issues or not all(known.fullmatch(line) for line in issues):
        raise SystemExit(check.returncode)
    print('Only the known Gradio/Decord base-image exceptions were reported.', flush=True)
PYTHON

sudo docker run --rm --init --platform linux/amd64 --mount "$mount_cache" -e MODELSCOPE_CACHE=/model-cache \
    --entrypoint timeout "$candidate" --kill-after=30s 5m python -u "$test_script" --sampler-config
sudo docker run --rm --init --platform linux/amd64 --mount "$mount_cache" -e MODELSCOPE_CACHE=/model-cache \
    --entrypoint timeout "$candidate" --kill-after=30s 15m /opt/twinkle-qwen4/bin/python -u "$test_script" --cpu
sudo docker push "$candidate"
printf '\nPublished CPU-checked candidate\n%s\n' "$candidate"
