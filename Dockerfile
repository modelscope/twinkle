# ---------- Stage 0: grab pre-built binaries ----------
FROM redis:7.4.9 AS redis
FROM modelscope-registry.cn-hangzhou.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda13.0.3-py312-torch2.14.0-vllm0.33.0-modelscope1.40.3-swift4.6.0@sha256:88edb21910b71f88924e3dea013b2dd383527adac9a3e32035cdeb574eb2e0b3

# Put the real CUDA runtime ahead of package-private stubs, then keep the forward-compat
# driver shim and pip cuDNN ahead of apt cuDNN.
ENV LD_LIBRARY_PATH="/usr/local/cuda-13.0/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/cuda/compat:/usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}"

ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

WORKDIR /twinkle
COPY pyproject.toml VERSION README.md LICENSE ./
COPY src/ ./src/
COPY twinkle_cs/server/ ./twinkle_cs/server/
COPY twinkle_cs/client/ ./twinkle_cs/client/

# Resolve the pinned Swift revision and Twinkle together. Reuse compatible
# packages from the base image, including Ray via twinkle-server.
RUN --mount=type=cache,id=twinkle-cu130-py312-pip,target=/var/cache/twinkle-pip \
    python -m pip install --index-url "$PIP_INDEX_URL" --cache-dir /var/cache/twinkle-pip \
    --no-build-isolation --retries 5 --timeout 30 \
    --only-binary=torch,vllm,ray,megatron-core,sentence-transformers \
    "torch==2.14.0" "vllm==0.33.0" "megatron-core==0.20.0" \
    "datasets==4.8.4" "sentence-transformers==6.3.0" "flash-linear-attention==0.5.2" \
    "mcore-bridge @ https://codeload.github.com/modelscope/mcore-bridge/tar.gz/a5597f095ec0e4bb6ebb6ac2cbf61241fdfaee96" \
    "ms-swift[megatron] @ https://codeload.github.com/modelscope/ms-swift/tar.gz/126dcd3e644169ef28c70d71de2d3965f97df05e" \
    -e . -e ./twinkle_cs/server -e ./twinkle_cs/client

# Train and sample in the image's Python environment. Install Transformers last
# for the shared version override, using a mirror with the 5.26.0 wheel.
ARG TRANSFORMERS_PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/
RUN --mount=type=cache,id=twinkle-cu130-py312-pip,target=/var/cache/twinkle-pip \
    python -m pip install --index-url "$TRANSFORMERS_PIP_INDEX_URL" \
        --cache-dir /var/cache/twinkle-pip --retries 5 --timeout 30 --progress-bar raw \
        "transformers==5.26.0" "huggingface-hub==2.4.0" && \
    python -c 'from transformers import Qwen4MoeConfig; print(Qwen4MoeConfig.model_type)'
COPY cookbook/ ./cookbook/
COPY cookbook/client/server/twinkle-runtime.sh /usr/local/bin/twinkle-runtime
COPY cookbook/client/server/twinkle-runtime-common.sh /usr/local/bin/

# ---------- Redis server ----------
COPY --from=redis /usr/local/bin/redis-server /usr/local/bin/redis-server
COPY --from=redis /usr/local/bin/redis-cli /usr/local/bin/redis-cli
