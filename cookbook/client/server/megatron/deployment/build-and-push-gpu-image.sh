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
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    build_args+=(--build-arg "PIP_INDEX_URL=$PIP_INDEX_URL")
fi
if [[ -n "${TRANSFORMERS_PIP_INDEX_URL:-}" ]]; then
    build_args+=(--build-arg "TRANSFORMERS_PIP_INDEX_URL=$TRANSFORMERS_PIP_INDEX_URL")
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

sudo docker run --rm -i --platform linux/amd64 \
    --entrypoint python "$candidate" - <<'PYTHON'
import json
from importlib import metadata
import re
import subprocess
import sys

expected = {
    'modelscope': '1.40.3',
    'torch': '2.14.0',
    'vllm': '0.33.0',
    'transformers': '5.26.0',
    'huggingface-hub': '2.4.0',
    'datasets': '4.8.4',
    'megatron-core': '0.20.0',
    'sentence-transformers': '6.3.0',
}
for name in (*expected, 'mcore-bridge', 'ray', 'transformer-engine', 'twinkle-kit', 'ms-swift',
             'twinkle-server', 'twinkle-client', 'peft', 'tilelang', 'apache-tvm-ffi'):
    version = metadata.version(name)
    print(f'{name}=={version}', flush=True)
    if name in expected and version.split('+', 1)[0] != expected[name]:
        raise SystemExit(f'Expected {name}=={expected[name]}, got {version}')

for name, commit in (
    ('ms-swift', 'e1ac89d24f47cb8fd73a7245dd79df0959aec284'),
    ('mcore-bridge', 'a5597f095ec0e4bb6ebb6ac2cbf61241fdfaee96'),
):
    origin = json.loads(metadata.distribution(name).read_text('direct_url.json') or '{}')
    if origin.get('url') != f'https://codeload.github.com/modelscope/{name}/tar.gz/{commit}':
        raise SystemExit(f'The installed {name} revision does not match the runtime pin.')
    print(f'{name} revision {commit}', flush=True)
from ray import serve  # noqa: F401
from twinkle_server.launcher import launch_server  # noqa: F401
from twinkle_client import init_tinker_client  # noqa: F401
from sentence_transformers import SentenceTransformer  # noqa: F401
from swift.dev import template_contract  # noqa: F401
from swift.dev.model.multi_lora_sentence_transformer_model import MultiLoraSentenceTransformerModel  # noqa: F401
from transformers import Gemma4ForConditionalGeneration, Gemma4UnifiedForConditionalGeneration  # noqa: F401
check = subprocess.run(
    [sys.executable, '-m', 'pip', 'check'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
)
print(check.stdout, end='', flush=True)
if check.returncode:
    # Only allow the declared bounds exceeded by the pinned Transformers and Hub.
    known = re.compile(
        r'(?:gradio 5\.32\.1 has requirement (?:pillow|pydantic|starlette)[^,]*.*, but you have .*'
        r'|decord 0\.6\.0 is not supported on this platform'
        r'|datasets 4\.8\.4 has requirement huggingface-hub[^ ]*<2\.0[^ ]*, but you have huggingface-hub 2\.4\.0\.'
        r'|vllm 0\.33\.0 has requirement transformers[^ ]*<5\.21\.0[^ ]*, but you have transformers 5\.26\.0\.'
        r'|ms-swift [^ ]+ has requirement transformers[^ ]*<5\.23\.0[^ ]*, but you have transformers 5\.26\.0\.)'
    )
    issues = check.stdout.splitlines()
    if check.returncode != 1 or not issues or not all(known.fullmatch(line) for line in issues):
        raise SystemExit(check.returncode)
    print('Only the documented dependency exceptions were reported.', flush=True)
PYTHON

sudo docker run --rm --init --platform linux/amd64 --mount "$mount_cache" -e MODELSCOPE_CACHE=/model-cache \
    --entrypoint timeout "$candidate" --kill-after=30s 5m python -u "$test_script" --sampler-config
sudo docker run --rm --init --platform linux/amd64 --mount "$mount_cache" -e MODELSCOPE_CACHE=/model-cache \
    --entrypoint timeout "$candidate" --kill-after=30s 15m python -u "$test_script" --cpu
sudo docker push "$candidate"
printf '\nPublished CPU-checked candidate\n%s\n' "$candidate"
