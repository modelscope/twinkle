# XPU (Kunlunxin) Setup Guide

This document describes how to install and use the Twinkle framework in a Kunlunxin XPU (P800 series) environment.

## How XPU support works

Unlike the Ascend NPU, the Kunlunxin XPU **does not introduce a separate device type** in Twinkle. It relies on `torch_xmlir` to rewrite the `torch.cuda` symbols at import time:

- `torch.cuda.is_available()` returns `True`, and the device appears as `cuda:N`
- `libbkcl.so` (BKCL) is mounted into PyTorch as the `nccl` backend (XCCL)
- `CUDA_VISIBLE_DEVICES` is taken over by the XPU runtime

Thanks to this "cuda-alike" route, most of Twinkle's GPU code path can be reused as is. Only a few CUDA-specific assumptions that the symbol rewriting does not cover need adaptation. So the `XPU` platform **inherits from `GPU`** (`src/twinkle/utils/platforms/xpu.py`) instead of being a fully separate device backend like the NPU.

## Environment requirements

The adaptation was verified inside the vendor container image (`kylin_v11-vllm_021_swift:*`). The confirmed component matrix is:

| Component | Version | Description |
|---|---|---|
| OS / Python | Kylin V11 / 3.10.14 | Measured in the vendor container; the current `requires-python` is `>=3.11,<3.14` |
| torch | 2.9.0 | Rewritten by the `torch_xmlir` symbol rewriting |
| vllm / vllm_kunlun | 0.21.0 / 0.21.0.dev0 (0.25.1 also re-verified) | `KunlunPlatform: device_type="cuda", dist_backend="nccl"` |
| megatron-core / transformers / triton | 0.16.1 / 5.9.0 / 3.5.0 | triton uses the xmlir backend |
| XPU kernels | xpu_flash_attn, xpu_fla, kunlun_ops, xspeedgate_ops, xformers | Provided by the vendor container |

**Notes**:
- The Kunlunxin driver, `torch_xmlir`, and the XPU builds of `torch` / `vllm_kunlun` are provided by Kunlunxin (usually through the vendor container image). Twinkle does not install them.
- `vllm_kunlun` and its dependencies come from Kunlunxin; some operators currently have dtype restrictions (see [Known limitations](#known-limitations)).

## Supported hardware

- Kunlunxin P800 (OAM), verified on a single-node 8-card environment

## Installation steps

### 1. Prepare the XPU environment

Use the container image provided by Kunlunxin (or a host machine that already has the Kunlunxin driver, `torch_xmlir`, and the XPU builds of `torch` / `vllm` / `vllm_kunlun` installed). Twinkle does not manage these components.

### 2. Install Twinkle

Install from source with `--no-deps` so that pip does not overwrite the vendor `torch` / `vllm` builds:

```bash
git clone https://github.com/modelscope/twinkle.git
cd twinkle
pip install -e . --no-deps
pip install pyzmq
# if the container lacks debugging/runtime helper dependencies:
pip install h5py prettytable func_timeout ray redis
```

### 3. Verify the installation

Create a test script `verify_xpu.py`:

```python
import torch
import twinkle  # triggers ensure_xpu_compat()
from twinkle.utils.platforms import Platform

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA (XPU) available: {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count()}")
print(f"Detected platform: {Platform.get_platform().__name__}")

if torch.cuda.is_available():
    x = torch.randn(3, 3).cuda()
    y = torch.randn(3, 3).cuda()
    print(f"XPU computation test passed: {(x + y).shape}")
```

Run the check:

```bash
python verify_xpu.py
```

A successful run prints `Detected platform: XPU`, `CUDA (XPU) available: True`, and the correct device count. Platform detection is based on whether `xpu-smi` is on the `PATH`.

## Verified capabilities

The following capabilities have been verified end to end on the Kunlunxin P800 (single node, 8 cards):

| Capability | Backend | Status | Notes |
|---|---|---|---|
| FSDP2 LoRA SFT | transformers | ✅ Verified | Single card; loss converges as on GPU |
| vLLM sampling (TP=1) | vLLM | ✅ Verified | Requires `enforce_eager=True`; text-only models |
| vLLM sampling (TP=2) | vLLM | ✅ Verified | Tensor parallel |
| GRPO (colocate) | native_fsdp | ✅ Verified | Full-weight sync (`merge_and_sync=True`); relay ~0.7 GB/s |
| Megatron LoRA (TP=2) | Megatron | ✅ Verified | Zero changes on the Twinkle side; cuda-alike route |
| Weight sync (training↔sampling) | XCCL | ✅ Verified | Through `XCCLCheckpointEngine`; single-node relay |

## Known limitations

The following are limitations of the current Kunlunxin XPU stack (vendor kernel / `vllm_kunlun`), not problems in the Twinkle logic:

- **LoRA sampling is unavailable**: a `vLLMSampler` with `enable_lora=True` fails to start. The underlying LoRA operators (`bgmv_shrink_cluster`, `sgmv_expand_sdnn`, `sgmv_expand_slice`) only support fp16 on the 0.21 stack. For RL, use full-weight sync (`merge_and_sync=True`). (The 0.25.1 stack adds a bf16 adaptation layer from the vendor, but the LoRA path still has other problems.)
- **Some models need fp16**: the GDN FLA operator only supports fp16, so Qwen3.5 inference must use float16.
- **CUDA graph is disabled**: vLLM needs `enforce_eager=True`; graph capture on XPU has not been verified yet.
- **Multimodal (Qwen-VL) is blocked**: the ViT SDPA operator triggers hardware-level `kl3ChannelCheckErrors` / `noc idle timeout`, and the card needs a physical reset. Use text-only models.
- **Single node only**: the multi-node (inter-node/intra-node) broadcast of `XCCLCheckpointEngine` is implemented but not verified yet; only the single-node relay mode is verified currently.
- **`logprobs` with vllm_kunlun 0.25.1**: the logprobs path may return NaN/uninitialized top-logprob token ids, which causes a tokenizer `OverflowError`. Reported to the vendor.

## Platform internals (reference)

The XPU adaptation is concentrated in a few files:

- `src/twinkle/utils/platforms/xpu.py` — the `XPU` platform (inherits `GPU`); `ensure_xpu_compat()` replaces the native Intel-XPU stubs in `torch.xpu`; provides a device UUID fallback chain for vLLM (`current_platform` → `xpu-smi -q` Bus Id → `xpu-smi -L` UUID → sha1).
- `src/twinkle/utils/platforms/base.py` — detects the XPU through `xpu-smi` on the `PATH`.
- `src/twinkle/infra/_ray/ray_helper.py` — registers the cuda-alike GPU count through `ray.init(num_gpus=N)` (Ray cannot discover the XPU automatically). Remote workers started through `ray start` need `--num-gpus` passed manually.
- `src/twinkle/checkpoint_engine/xpu_checkpoint_engine.py` — `XCCLCheckpointEngine` (see the checkpoint engine documentation).

## References

- [vLLM-Kunlun](https://github.com/baidu/vLLM-Kunlun)
- [Twinkle GitHub](https://github.com/modelscope/twinkle)
- [Twinkle documentation](https://twinkle.readthedocs.io/)

## Getting help

If you run into problems:

1. **Open an issue**: [Twinkle GitHub Issues](https://github.com/modelscope/twinkle/issues)
2. **Vendor stack issues** (LoRA operators, logprobs, multimodal): report them to Kunlunxin / vLLM-Kunlun.
