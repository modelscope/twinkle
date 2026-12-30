# NPU（昇腾）开箱指南

本文档介绍如何在华为昇腾 NPU 环境下安装和使用 Twinkle 框架。

## 环境要求

Twinkle 支持 Python `>=3.11,<3.14`。基础训练建议用 Python 3.11，使用 Megatron 或 vLLM 时建议先建 Python 3.12 环境。

| 组件 | 基础训练建议下限 | 训练安装示例 | 昇腾 A2（910B3）vLLM 测试环境 |
| --- | --- | --- | --- |
| Python | 3.11 | 3.11 | 3.12 |
| CANN | 8.5.1 | 按 torch_npu 配套选择 | 9.2.1 |
| PyTorch | 2.7.1 | 2.10.0 | 2.10.0 |
| torch_npu | 2.7.1.post4 | 2.10.0.post4 | 2.10.0.post7 |
| vLLM | 可选 | — | 0.30.0 |
| vLLM-Ascend | 可选 | — | 0.30.0.post2 |

请按 [Ascend PyTorch 版本配套表](https://gitcode.com/Ascend/pytorch) 选择驱动、固件、CANN、PyTorch 和 torch_npu。各组件满足下限后仍需检查配套关系，torch_npu 的 `.postN` 表示补丁版本。

## 支持的硬件

本文以昇腾 910 系列为例。vLLM-Ascend 的 pip 安装步骤仅适用于 A2，其他设备请按官方指南选择镜像或源码安装。

## 安装步骤

### 1. 安装昇腾运行环境

按 [CANN 安装指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html) 安装驱动、固件、Toolkit、对应芯片的算子包和按需使用的 NNAL。每次启动新终端时，按实际安装路径加载环境。以下以 CANN 9.2 和 NNAL 为例。

```bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

基础训练可使用下面的组合。复现上表的 A2 推理环境时，将 `torch_npu` 换为 `2.10.0.post7`，并使用 CANN 9.2.1。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch_npu==2.10.0.post4 decorator \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
```

### 2. 安装 Twinkle

```bash
git clone https://github.com/modelscope/twinkle.git
cd twinkle
python -m pip install -e .
```

### 3. 安装 vLLM 和 vLLM-Ascend（可选）

使用 `vLLMSampler` 时，Twinkle 的 `vllm` 可选依赖要求 `>=0.29.0,<0.36.0`。以下以 [vLLM-Ascend 0.30.0.post2](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2) 为例。请先按 [vLLM-Ascend 0.30.0 官方安装指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html) 准备系统依赖，再构建不含 CUDA 的 vLLM 核心包，由插件提供昇腾支持。

> **已知依赖冲突**
>
> vLLM 0.30.0 要求 `fastapi>=0.133,<0.137`，插件要求 `fastapi<0.124`。A2 测试环境中的 `triton-ascend==3.6.0.post2` 要求 `numpy==1.26.4`，Twinkle 要求 `numpy>=2,<2.3`。
>
> A2 短测使用了 `fastapi==0.136.3` 和 `numpy==2.2.6`，仍有依赖冲突。请在独立环境中执行以下命令，安装插件时 pip 可能降级这两个包。安装后用 `pip check` 和 `pip show` 核对结果。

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

在昇腾上启用休眠模式或使用 `twinkle_delta_hccl` 增量同步时，Twinkle 默认将 `additional_config.weight_nz_mode` 设为 `0`。
用户显式设置的值优先。vLLM-Ascend 0.30 在唤醒或开始更新权重时会拒绝非零值。

### 4. 验证安装

创建测试脚本 `verify_npu.py`：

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

    # 简单测试
    x = torch.randn(3, 3).npu()
    y = torch.randn(3, 3).npu()
    z = x + y
    print(f"NPU computation test passed: {z.shape}")
```

运行验证：

```bash
python verify_npu.py
```

输出 `NPU available: True` 和计算结果说明 PyTorch 可以在 NPU 上运行。安装了 vLLM 的用户还可以检查版本和插件是否识别到 `npu`。

```bash
python - <<'PY'
from importlib.metadata import version
from vllm.platforms import current_platform

print(version("vllm"), version("vllm-ascend"), current_platform.device_type)
assert current_platform.device_type == "npu"
PY
```

### 5. 安装 Megatron 后端依赖（可选）

以下示例采用 [MegatronAdaptor 官方配套版本](https://gitcode.com/Ascend/MegatronAdaptor/blob/core_r0.18.0/docs/zh/release_notes_ma.md)，使用 Python 3.12、CANN 9.2.x 和 PyTorch 2.10.0。按 [MegatronAdaptor 安装指南](https://gitcode.com/Ascend/MegatronAdaptor/blob/core_r0.18.0/docs/zh/install_guide.md) 和 [TransformerEngineNPU 安装指南](https://gitcode.com/Ascend/TransformerEngineNPU/blob/26.2.0_release_v2.17/docs/zh/install_guide.md) 准备编译依赖和 Triton-Ascend 3.6.0。

- 与 vLLM-Ascend 0.30.0.post2 共用环境时，保留插件指定的 `triton-ascend==3.6.0.post2`。
- 使用 TransformerEngineNPU 时，请勿同时安装提供同名模块的 NVIDIA Transformer Engine。
- Twinkle 优先加载 MegatronAdaptor，仅在找不到它时回退到旧版 MindSpeed。

从源码安装 Megatron-Core 0.18.2 和配套组件。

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

按加载顺序检查模块路径，确认使用了上面的源码。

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

### 6. 为 Qwen3.5/3.6/3.8/4.0 安装 FLA 和 Triton-Ascend

在 Transformers 后端，可使用 FLA（Flash Linear Attention）加速 Qwen3.5/3.6/3.8/4.0 模型中的 GatedDeltaNet（GDN）层。启用 `packing` 或 `padding_free` 时，GDN 层需要 NPU 版 FLA 算子。

请参考 [FLA 官方安装指南](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md#ascend-npu)，选择与 CANN、PyTorch 和 torch_npu 配套的 Triton-Ascend。已安装兼容版本时，跳过第一条命令。

```bash
python -m pip install triton-ascend --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple

mkdir -p "$HOME/twinkle-npu"
pushd "$HOME/twinkle-npu"
git clone -b main https://github.com/fla-org/flash-linear-attention.git
python -m pip install -e ./flash-linear-attention
popd
```

### 7. NPU Patch 环境变量配置

Twinkle 在 NPU 环境下默认启用模型层补丁，可通过以下环境变量进行细粒度控制：

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `TWINKLE_NPU_FLA` | 设为 `0` 可关闭 Qwen3.5/3.6/3.8/4.0 中 GDN 层的 NPU FLA 补丁。使用 `packing` 或 `padding_free` 时请保持启用 | `1`（启用） |
| `TWINKLE_NPU_GATED_RMSNorm_FP32` | 仅对 NPU 上的普通 RMSNorm（`rms_norm`）启用 FP32 计算 | `0`（关闭） |

**使用示例**：

```bash
# 仅在未使用 packing 和 padding_free 时关闭 FLA 补丁
export TWINKLE_NPU_FLA=0

# 强制 NPU 的 rms_norm 算子使用 FP32 计算
export TWINKLE_NPU_GATED_RMSNorm_FP32=1
```

## 快速开始

仓库提供了 [`cookbook/megatron/ascend/`](https://github.com/modelscope/twinkle/tree/main/cookbook/megatron/ascend) 下的 Megatron NPU smoke 示例。从 Twinkle 仓库根目录执行以下命令，运行稠密模型示例。

```bash
cd cookbook/megatron/ascend
bash tp_npu.sh
```

脚本使用八张 NPU，运行结合 TP/PP/DP 并行的短程 LoRA 训练循环。当前暂未提供 NPU 专用的 GRPO 和 Tinker 服务端配置示例。

### 更多示例

MoE 训练 smoke 示例参见 `cookbook/megatron/ascend/tp_moe_npu.py` 和 `cookbook/megatron/ascend/tp_moe_cp_npu.py`。

## 并行策略

Twinkle 在 NPU 上目前支持以下**经过验证**的并行策略：

| 并行类型 | 说明 | NPU 支持 | 验证状态 |
|---------|------|---------|---------|
| DP (Data Parallel) | 数据并行 | ✅ | 暂无对应 cookbook 示例 |
| FSDP (Fully Sharded Data Parallel) | 完全分片数据并行 | ✅ | 暂无对应 cookbook 示例 |
| TP (Tensor Parallel) | 张量并行（Megatron） | ✅ | 已验证（见 `cookbook/megatron/ascend/tp_npu.py`） |
| PP (Pipeline Parallel) | 流水线并行（Megatron） | ✅ | 已验证（见 `cookbook/megatron/ascend/tp_npu.py`） |
| CP (Context Parallel) | 上下文并行 | ✅ | 已验证（见 `cookbook/megatron/ascend/tp_moe_cp_npu.py`） |
| EP (Expert Parallel) | 专家并行（MoE） | ✅ | 已验证（见 `cookbook/megatron/ascend/tp_moe_npu.py`） |

**图例说明**：
- ✅ 已验证：有实际运行示例代码
- 🚧 待验证：理论上支持但暂无 NPU 验证示例
- ❌ 不支持：当前版本不可用

### DP + FSDP 示例

当前 NPU 文档暂不提供对应的 cookbook 代码片段。

**Megatron 后端说明**：Twinkle 的 Megatron NPU 路径已经提供了可直接运行的 smoke 示例，安装和运行依赖请参考上面的 “Megatron 后端依赖” 小节。当前优先建议先验证 `cookbook/megatron/ascend/tp_npu.py`，再逐步切到 `cookbook/megatron/ascend/tp_moe_npu.py` 和 `cookbook/megatron/ascend/tp_moe_cp_npu.py`。

## 常见问题

### 1. torch_npu 版本不匹配

先检查当前环境的包版本和依赖，再按 [Ascend PyTorch 配套表](https://gitcode.com/Ascend/pytorch) 核对 CANN、PyTorch 和 torch_npu。

```bash
python -m pip show torch torch-npu
python -m pip check
```

## 功能支持情况

基于实际代码验证的功能支持矩阵：

| 功能 | GPU | NPU | 验证示例 | 说明 |
|------|-----|-----|---------|------|
| SFT + LoRA | ✅ | ✅ | - | 暂无对应 cookbook 示例 |
| GRPO | ✅ | ✅ | - | 暂无对应 cookbook 示例 |
| DP 并行 | ✅ | ✅ | - | 暂无对应 cookbook 示例 |
| FSDP 并行 | ✅ | ✅ | - | 暂无对应 cookbook 示例 |
| Ray 分布式 | ✅ | ✅ | - | 暂无对应 cookbook 示例 |
| vLLMSampler | ✅ | ✅ | - | 暂无对应 cookbook 示例 |
| 全量微调 | ✅ | ✅ | - | 已验证可用 |
| QLoRA | ✅ | ❌ | - | 量化算子暂不支持 |
| DPO | ✅ | 🚧 | - | 理论支持，待验证 |
| Megatron TP/PP | ✅ | ✅ | `cookbook/megatron/ascend/tp_npu.py` | 已验证（见上文「并行策略」） |
| Flash Attention | ✅ | ⚠️ | - | 部分算子不支持 |

**图例说明**：
- ✅ **已验证**：有实际运行示例，确认可用
- 🚧 **待验证**：理论上支持但暂无 NPU 环境验证
- ⚠️ **部分支持**：可用但有限制或性能差异
- ❌ **不支持**：当前版本不可用

**使用建议**：
1. 优先使用标记为“已验证”的功能，稳定性有保障
2. “待验证”功能可以尝试，但可能遇到兼容性问题
3. 遇到问题时，参考对应的示例代码进行配置

## 示例代码

当前可用的 NPU smoke 示例：

- [稠密模型：`tp_npu.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/ascend/tp_npu.py)
- [MoE 模型：`tp_moe_npu.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/ascend/tp_moe_npu.py)
- [MoE 加上下文并行：`tp_moe_cp_npu.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/ascend/tp_moe_cp_npu.py)


## 参考资源

- [昇腾社区官网](https://www.hiascend.com/)
- [CANN 软件安装指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html)
- [torch_npu GitHub](https://github.com/Ascend/pytorch)
- [Twinkle GitHub](https://github.com/modelscope/twinkle)
- [Twinkle 文档](https://twinkle.readthedocs.io/)

## 获取帮助

如果您在使用过程中遇到问题：

1. **查看日志**：设置环境变量 `ASCEND_GLOBAL_LOG_LEVEL=1` 获取详细日志
2. **提交 Issue**：[Twinkle GitHub Issues](https://github.com/modelscope/twinkle/issues)
3. **社区讨论**：[昇腾社区论坛](https://www.hiascend.com/forum)

## 下一步

- 📖 阅读 [快速开始](快速开始.md) 了解更多训练示例
- 📖 阅读 [安装指南](安装.md) 了解其他平台的安装
- 🚀 浏览 `cookbook/` 目录查看完整示例代码
- 💡 查看 [Twinkle 文档](https://twinkle.readthedocs.io/) 了解高级功能
