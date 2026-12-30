# NPU (Ascend) Setup Guide

This document describes how to install and use the Twinkle framework in a Huawei Ascend NPU environment.

## Environment requirements

Twinkle supports Python `>=3.11,<3.14`. Use Python 3.11 for basic training. For Megatron or vLLM, start with a Python 3.12 environment.

| Component | Suggested minimum for training | Training example | Ascend A2 (910B3) vLLM test environment |
| --- | --- | --- | --- |
| Python | 3.11 | 3.11 | 3.12 |
| CANN | 8.5.1 | Match torch_npu | 9.2.1 |
| PyTorch | 2.7.1 | 2.10.0 | 2.10.0 |
| torch_npu | 2.7.1.post4 | 2.10.0.post4 | 2.10.0.post7 |
| vLLM | Optional | — | 0.30.0 |
| vLLM-Ascend | Optional | — | 0.30.0.post2 |

Use the [Ascend PyTorch compatibility table](https://gitcode.com/Ascend/pytorch) to select a compatible driver, firmware, CANN, PyTorch and torch_npu combination. Check the pairing even when each component meets the minimum. The `.postN` suffix identifies a torch_npu patch release.

## Supported hardware

This guide uses the Ascend 910 series as an example. The vLLM-Ascend pip instructions apply only to A2. For other devices, follow the official image or source build instructions.

## Installation steps

### 1. Install the Ascend runtime

Follow the [CANN installation guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html) to install the driver, firmware, toolkit, operator package for your device and NNAL if needed. Load the environment in each new shell. Adjust these example paths for CANN 9.2 and NNAL to match your installation.

```bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

Use the following packages for basic training. To reproduce the A2 inference environment above, change `torch_npu` to `2.10.0.post7` and use CANN 9.2.1.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch_npu==2.10.0.post4 decorator \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
```

### 2. Install Twinkle

```bash
git clone https://github.com/modelscope/twinkle.git
cd twinkle
python -m pip install -e .
```

### 3. Install vLLM and vLLM-Ascend (optional)

For `vLLMSampler`, Twinkle's `vllm` extra requires `>=0.29.0,<0.36.0`. This example uses [vLLM-Ascend 0.30.0.post2](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2). Install the system dependencies in the [official vLLM-Ascend 0.30.0 installation guide](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html), then build vLLM without CUDA. The plugin provides Ascend support.

> **Known dependency conflicts**
>
> vLLM 0.30.0 requires `fastapi>=0.133,<0.137`, while the plugin requires `fastapi<0.124`. In the A2 test environment, `triton-ascend==3.6.0.post2` requires `numpy==1.26.4`, while Twinkle requires `numpy>=2,<2.3`.
>
> The A2 smoke test used `fastapi==0.136.3` and `numpy==2.2.6` with these conflicts still present. Run the commands below in an isolated environment. Installing the plugin may downgrade both packages. Check the result with `pip check` and `pip show`.

```bash
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.30.0 \
  python -m pip install --no-binary vllm vllm==0.30.0 \
  --extra-index-url https://download.pytorch.org/whl/cpu/
python -m pip install vllm-ascend==0.30.0.post2 \
  --extra-index-url https://download.pytorch.org/whl/cpu/ \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
python -m pip show fastapi numpy
python -m pip check
```

On Ascend, sleep mode and `twinkle_delta_hccl` weight transfers default `additional_config.weight_nz_mode` to `0`.
Explicit settings take precedence. vLLM-Ascend 0.30 rejects nonzero values on wake-up or when starting a weight update.

### 4. Verify the installation

Create a test script `verify_npu.py`:

```python
import torch
import torch_npu

print(f"PyTorch version: {torch.__version__}")
print(f"torch_npu version: {torch_npu.__version__}")
print(f"NPU available: {torch.npu.is_available()}")
print(f"NPU device count: {torch.npu.device_count()}")

if torch.npu.is_available():
    print(f"Current NPU device: {torch.npu.current_device()}")
    print(f"NPU device name: {torch.npu.get_device_name(0)}")

    # simple test
    x = torch.randn(3, 3).npu()
    y = torch.randn(3, 3).npu()
    z = x + y
    print(f"NPU computation test passed: {z.shape}")
```

Run the check:

```bash
python verify_npu.py
```

If the script prints `NPU available: True` and the computation result, PyTorch can run on the NPU. If you installed vLLM, also check the package versions and confirm that the plugin detects `npu`.

```bash
python - <<'PY'
from importlib.metadata import version
from vllm.platforms import current_platform

print(version("vllm"), version("vllm-ascend"), current_platform.device_type)
assert current_platform.device_type == "npu"
PY
```

### 5. Install the Megatron backend dependencies (optional)

This example follows the [MegatronAdaptor compatibility matrix](https://gitcode.com/Ascend/MegatronAdaptor/blob/core_r0.18.0/docs/en/release_notes_ma.md) and uses Python 3.12, CANN 9.2.x and PyTorch 2.10.0. Follow the [MegatronAdaptor installation guide](https://gitcode.com/Ascend/MegatronAdaptor/blob/core_r0.18.0/docs/en/install_guide.md) and [TransformerEngineNPU installation guide](https://gitcode.com/Ascend/TransformerEngineNPU/blob/26.2.0_release_v2.17/docs/en/install_guide.md) to prepare the build dependencies and Triton-Ascend 3.6.0.

- If you share the environment with vLLM-Ascend 0.30.0.post2, keep the plugin's required `triton-ascend==3.6.0.post2`.
- Install only TransformerEngineNPU on Ascend because NVIDIA Transformer Engine provides the same module name.
- Twinkle loads MegatronAdaptor first and falls back to legacy MindSpeed only if MegatronAdaptor is absent.

Install Megatron-Core 0.18.2 and the matching components from source.

```bash
mkdir -p "$HOME/twinkle-npu"
pushd "$HOME/twinkle-npu"
git clone -b core_r0.18.0 https://gitcode.com/Ascend/MegatronAdaptor.git
git clone -b 26.2.0_release_v2.17 https://gitcode.com/Ascend/TransformerEngineNPU.git
git clone -b core_v0.18.2 https://github.com/NVIDIA/Megatron-LM.git
git clone -b main https://github.com/modelscope/mcore-bridge.git

python -m pip install -e ./MegatronAdaptor
python -m pip install 'setuptools>=69.5.1' 'packaging>=26.2' einops nvdlfw_inspect
python -m pip install --no-build-isolation -e ./TransformerEngineNPU
python -m pip install -e ./Megatron-LM -e ./mcore-bridge

export MEGATRON_LM_PATH="$PWD/Megatron-LM"
export PYTHONPATH="$MEGATRON_LM_PATH${PYTHONPATH:+:$PYTHONPATH}"
popd
```

Import the modules in order and check that their paths point to the source trees above.

```bash
python - <<'PY'
import megatron_adaptor
import megatron.core
import transformer_engine
import mcore_bridge

for module in (megatron_adaptor, megatron.core, transformer_engine, mcore_bridge):
    print(module.__name__, module.__file__)
PY
```

### 6. Install FLA and Triton-Ascend for Qwen3.5/3.6/3.8/4.0

On the Transformers backend, Flash Linear Attention (FLA) can accelerate GatedDeltaNet (GDN) layers in Qwen3.5/3.6/3.8/4.0 models. These layers require the NPU FLA kernels when you enable `packing` or `padding_free`.

See the [official FLA installation guide](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md#ascend-npu) to select a Triton-Ascend version compatible with CANN, PyTorch and torch_npu. Skip the first command if you already have a compatible version.

```bash
python -m pip install triton-ascend --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple

mkdir -p "$HOME/twinkle-npu"
pushd "$HOME/twinkle-npu"
git clone -b main https://github.com/fla-org/flash-linear-attention.git
python -m pip install -e ./flash-linear-attention
popd
```

### 7. NPU patch environment variables

Twinkle enables the model-layer patches on NPU by default. You can control them at a fine granularity with the following environment variables:

| Environment variable | Description | Default |
| --- | --- | --- |
| `TWINKLE_NPU_FLA` | Set to `0` to disable the NPU FLA patch for GDN layers in Qwen3.5/3.6/3.8/4.0. Keep it enabled when using `packing` or `padding_free`. | `1` (enabled) |
| `TWINKLE_NPU_GATED_RMSNorm_FP32` | Enables FP32 computation only for standard RMSNorm (`rms_norm`) on NPU | `0` (disabled) |

**Usage example**:

```bash
# Disable the FLA patch only when both packing and padding_free are off
export TWINKLE_NPU_FLA=0

# run the NPU rms_norm kernel in FP32
export TWINKLE_NPU_GATED_RMSNorm_FP32=1
```

## Quick start

The repository provides Megatron NPU smoke examples under [`cookbook/megatron/ascend/`](https://github.com/modelscope/twinkle/tree/main/cookbook/megatron/ascend). Run the following commands from the Twinkle repository root to try the dense model example.

```bash
cd cookbook/megatron/ascend
bash tp_npu.sh
```

The script uses eight NPUs and runs a short LoRA training loop that combines TP/PP/DP parallelism. NPU-specific GRPO and Tinker server configuration examples are not provided yet.

### More examples

For MoE training smoke examples, see `cookbook/megatron/ascend/tp_moe_npu.py` and `cookbook/megatron/ascend/tp_moe_cp_npu.py`.

## Parallel strategies

Twinkle currently supports the following **verified** parallel strategies on NPU:

| Parallel type | Description | NPU support | Verification status |
|---------|------|---------|---------|
| DP (Data Parallel) | Data parallel | ✅ | No cookbook example yet |
| FSDP (Fully Sharded Data Parallel) | Fully sharded data parallel | ✅ | No cookbook example yet |
| TP (Tensor Parallel) | Tensor parallel (Megatron) | ✅ | Verified (see `cookbook/megatron/ascend/tp_npu.py`) |
| PP (Pipeline Parallel) | Pipeline parallel (Megatron) | ✅ | Verified (see `cookbook/megatron/ascend/tp_npu.py`) |
| CP (Context Parallel) | Context parallel | ✅ | Verified (see `cookbook/megatron/ascend/tp_moe_cp_npu.py`) |
| EP (Expert Parallel) | Expert parallel (MoE) | ✅ | Verified (see `cookbook/megatron/ascend/tp_moe_npu.py`) |

**Legend**:
- ✅ Verified: runnable example code exists
- 🚧 Pending verification: supported in theory but no NPU verification example yet
- ❌ Not supported: not available in the current version

### DP + FSDP example

The NPU documentation does not provide a corresponding cookbook code snippet yet.

**Megatron backend notes**: Twinkle's Megatron NPU path already provides runnable smoke examples; for installation and runtime dependencies, see the "Install the Megatron backend dependencies" section above. The current recommendation is to verify `cookbook/megatron/ascend/tp_npu.py` first, then move step by step to `cookbook/megatron/ascend/tp_moe_npu.py` and `cookbook/megatron/ascend/tp_moe_cp_npu.py`.

## FAQ

### 1. torch_npu version mismatch

Check the installed packages and dependencies, then verify CANN, PyTorch and torch_npu against the [Ascend PyTorch compatibility table](https://gitcode.com/Ascend/pytorch).

```bash
python -m pip show torch torch-npu
python -m pip check
```

## Feature support

Feature support matrix based on verification against the actual code:

| Feature | GPU | NPU | Verification example | Notes |
|------|-----|-----|---------|------|
| SFT + LoRA | ✅ | ✅ | - | No cookbook example yet |
| GRPO | ✅ | ✅ | - | No cookbook example yet |
| DP parallelism | ✅ | ✅ | - | No cookbook example yet |
| FSDP parallelism | ✅ | ✅ | - | No cookbook example yet |
| Ray distributed | ✅ | ✅ | - | No cookbook example yet |
| vLLMSampler | ✅ | ✅ | - | No cookbook example yet |
| Full-parameter fine-tuning | ✅ | ✅ | - | Verified usable |
| QLoRA | ✅ | ❌ | - | Quantization operators not supported yet |
| DPO | ✅ | 🚧 | - | Supported in theory, pending verification |
| Megatron TP/PP | ✅ | ✅ | `cookbook/megatron/ascend/tp_npu.py` | Verified (see "Parallel strategies" above) |
| Flash Attention | ✅ | ⚠️ | - | Some operators not supported |

**Legend**:
- ✅ **Verified**: a runnable example exists and is confirmed usable
- 🚧 **Pending verification**: supported in theory but not verified on an NPU environment yet
- ⚠️ **Partially supported**: usable with limitations or performance differences
- ❌ **Not supported**: not available in the current version

**Usage advice**:
1. Prefer features marked "Verified"; their stability is guaranteed
2. "Pending verification" features can be tried, but you may run into compatibility issues
3. When you hit a problem, refer to the corresponding example code for configuration

## Example code

NPU smoke examples currently available:

- [Dense model: `tp_npu.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/ascend/tp_npu.py)
- [MoE model: `tp_moe_npu.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/ascend/tp_moe_npu.py)
- [MoE with context parallel: `tp_moe_cp_npu.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/ascend/tp_moe_cp_npu.py)


## References

- [Ascend community website](https://www.hiascend.com/)
- [CANN software installation guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html)
- [torch_npu GitHub](https://github.com/Ascend/pytorch)
- [Twinkle GitHub](https://github.com/modelscope/twinkle)
- [Twinkle documentation](https://twinkle.readthedocs.io/)

## Getting help

If you run into problems:

1. **Check the logs**: set the environment variable `ASCEND_GLOBAL_LOG_LEVEL=1` for detailed logs
2. **Open an issue**: [Twinkle GitHub Issues](https://github.com/modelscope/twinkle/issues)
3. **Community discussion**: [Ascend community forum](https://www.hiascend.com/forum)

## Next steps

- 📖 Read [Quick Start](Quick-Start.md) for more training examples
- 📖 Read the [Installation Guide](Installation.md) for installation on other platforms
- 🚀 Browse the `cookbook/` directory for the complete example code
- 💡 Check the [Twinkle documentation](https://twinkle.readthedocs.io/) for advanced features
