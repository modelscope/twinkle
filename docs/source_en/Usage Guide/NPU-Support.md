# NPU (Ascend) Setup Guide

This document describes how to install and use the Twinkle framework in a Huawei Ascend NPU environment.

## Environment requirements

The table shows a basic training setup. For vLLM inference, check the version combination in step 3 first.

| Component | Version requirement | Description |
|------|---------|------|
| Python | >= 3.11, < 3.14 | Required by the Twinkle framework |
| Ascend firmware and driver (HDK) | Latest version recommended | Hardware driver and firmware |
| CANN toolkit | 8.5.1 or later | Heterogeneous computing architecture |
| PyTorch | 2.7.1 | Deep learning framework |
| torch_npu | 2.7.1 | PyTorch adapter plugin for Ascend |

**Important**:
- Choose a PyTorch build compatible with your torch_npu release
- Python 3.11 is recommended for the best compatibility
- The CANN toolkit needs about 10GB+ of disk space

## Supported hardware

Twinkle currently supports the following Ascend NPU devices:

- Ascend 910 series
- Other compatible Ascend accelerator cards

## Installation steps

### 1. Install the NPU environment (driver, CANN, torch_npu)

Installing the NPU environment covers the Ascend driver, the CANN toolkit, PyTorch, and torch_npu.

**📖 Full installation tutorial**: [torch_npu official installation guide](https://gitcode.com/Ascend/pytorch/overview)

That document covers:
- Ascend driver (HDK) installation steps
- CANN toolkit installation steps
- PyTorch and torch_npu installation steps
- Version pairing notes

**Example training environment**
- Python: 3.11
- PyTorch: 2.7.1
- torch_npu: 2.7.1
- CANN: 8.5.1 or later

### 2. Install Twinkle

After the NPU environment is set up, install the Twinkle framework from source:

```bash
git clone https://github.com/modelscope/twinkle.git
cd twinkle
pip install -e ".[transformers,ray]"
```

### 3. Install vLLM and vLLM-Ascend (optional)

For `vLLMSampler`, install matching vLLM and vLLM-Ascend builds following the
[vLLM-Ascend release instructions](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2).
The Ascend 910B3 tests used vLLM 0.30.0, vLLM-Ascend 0.30.0.post2, CANN 9.2.1, PyTorch 2.10.0 and torch_npu 2.10.0.post7.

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

If the output shows `NPU available: True` and no error is raised, the installation succeeded.

**Note**: Twinkle does not provide a Docker image for NPU yet, so manual installation is recommended. For containerized deployment, refer to the official images from the Ascend community.

### 5. Install the Megatron backend dependencies

Use standalone MegatronAdaptor on every training node. Keep MindSpeed out of this environment because MegatronAdaptor automatically loads it when present and both patch sets would run. Follow the [MegatronAdaptor instructions](https://gitcode.com/Ascend/MegatronAdaptor) for PyTorch, torch_npu, Triton-Ascend and TransformerEngineNPU. This example targets the MCore 0.18 release line.

```bash
git clone -b core_v0.18.2 https://github.com/NVIDIA/Megatron-LM.git
git clone -b core_r0.18.0 https://gitcode.com/Ascend/MegatronAdaptor.git
git clone https://github.com/modelscope/mcore-bridge.git
pip install -e ./MegatronAdaptor
pip install --no-deps -e ./Megatron-LM
pip install -e ./mcore-bridge
export MEGATRON_LM_PATH="$PWD/Megatron-LM"
export ASCEND_RT_VISIBLE_DEVICES=0,1
```

On Ascend, importing `twinkle.utils` registers a one-shot import hook. Twinkle initializes MegatronAdaptor before the first import of `megatron.core` or `mcore_bridge`. Install the same dependencies on the Ray driver if it imports these modules during config validation or model construction. Availability checks alone do not load the adaptor. Verify in a fresh process.

```bash
python -c "import sys, twinkle.utils, megatron.core, mcore_bridge; assert 'megatron_adaptor' in sys.modules"
```

On Ascend 950DT with fla-core 0.5.2 and triton-ascend 3.6.0, the Megatron backend automatically uses the PyTorch GDN implementation from MegatronAdaptor.

### 6. Qwen3.5/3.6 FLA and Triton-Ascend version pairing

**Conditions for enabling FLA**

Qwen3.5/3.6 need the following to use FLA (Flash Linear Attention) on the transformers backend:

- Install `triton-ascend`
- Install `flash-linear-attention` >= 0.5.2 (fla ships its own Ascend backend dispatch `fla/backends/triton_ascend`; no MindSpeed or vendor-specific Triton kernel is needed)

```bash
pip install flash-linear-attention>=0.5.2
```

Twinkle delegates Qwen3.5 FLA directly to the native fla operators (`fla.modules.convolution.causal_conv1d` and `fla.ops.gated_delta_rule.chunk_gated_delta_rule`). On NPU, the fla backend dispatch routes to the `triton_ascend` backend automatically. This matches what ms-swift does (`swift.model.npu_patch.megatron_gdn.patch_megatron_gdn` replaces the GDN implementation of MegatronAdaptor with the upstream fla `chunk_gated_delta_rule`).

**Triton-Ascend version and CANN pairing**

| triton-ascend | CANN | Extra dependency |
| --- | --- | --- |
| 3.2.0 | 8.5.x | No need to install `triton` |
| 3.2.1 | 9.0.0 | `triton` needs to be installed |

> **Note**: If several fla versions are installed in the environment (for example, an old regular install shadows an editable install), make sure the version with the `triton_ascend` backend (>= 0.5.2) is loaded first. Verify with:
> ```python
> import fla; print(fla.__file__)  # should point to a 0.5.2+ install
> from fla.ops.gated_delta_rule.backends import gdr_registry
> print([b.backend_type for b in gdr_registry._get_sorted_backends()])  # should contain 'triton_ascend'
> ```

### 7. NPU patch environment variables

Twinkle enables the model-layer patches on NPU by default. You can control them at a fine granularity with the following environment variables:

| Environment variable | Description | Default |
| --- | --- | --- |
| `TWINKLE_NPU_FLA` | Enables Qwen3.5 Flash Linear Attention; set to `0` to force the fallback to the torch implementation | `1` (enabled) |
| `TWINKLE_NPU_GATED_RMSNorm_FP32` | Enables FP32 computation only for standard RMSNorm (`rms_norm`) on NPU | `0` (disabled) |

**Usage example**:

```bash
# turn off only FLA and keep the other fused operators
export TWINKLE_NPU_FLA=0

# run the NPU rms_norm kernel in FP32
export TWINKLE_NPU_GATED_RMSNorm_FP32=1
```

## Quick start

The repository provides Megatron NPU smoke examples under [`cookbook/megatron/ascend/`](https://github.com/modelscope/twinkle/tree/main/cookbook/megatron/ascend). Go to that directory and run the dense model example:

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

**Problem**: A version incompatibility warning or error appears after torch_npu is installed.

**Solution**:
- Make sure the torch and torch_npu versions match exactly
- Check that the CANN version is compatible with torch_npu

```bash
# show the current versions
python -c "import torch; import torch_npu; print(torch.__version__, torch_npu.__version__)"

# reinstall the matching versions
pip uninstall torch torch_npu -y
pip install torch==2.7.1
pip install torch_npu-2.7.1-cp311-cp311-linux_aarch64.whl
```

### 2. CANN toolkit version issues

**Problem**: The CANN version is incompatible with torch_npu.

**Solution**:
- Refer to the [Ascend community version pairing table](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC1alpha002/softwareinstall/instg/atlasdeploy_03_0015.html)
- Install the matching CANN toolkit version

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
- [CANN software installation guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC1alpha002/softwareinstall/instg/atlasdeploy_03_0001.html)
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
