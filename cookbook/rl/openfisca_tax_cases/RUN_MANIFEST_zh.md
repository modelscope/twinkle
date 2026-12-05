# 运行清单

本清单对应当前 [RESULTS_zh.md](RESULTS_zh.md) 中的门禁、训练和 30 个开发案件评测。

## 代码与模型

| 项 | 值 |
| --- | --- |
| 上游基线 | `3c569261ce10b9ef2a527bf31839684b70dadf99` |
| 基线分支 | `dev-swift-v5` |
| 基座模型 | `/workspace/shared_assets/models/Qwen/Qwen3.5-4B` |
| 服务注册 ID | `Qwen/Qwen3.5-4B` |
| 最终 LoRA | `twinkle://training_0ba78dcaeaee491d9d793209a5fd2d2c/weights/openfisca-tax-716-final` |

训练和评测提交前的关键文件 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `environment.py` | `0940dc16889d1df972873fa3ceda51eb9b794fa894ea8c9f087f0531d5d3d507` |
| `verifier.py` | `71e527750d0151db47576efbf0a0d1e58c3a8b9ab204ad1e39b5186cd350662e` |
| `tasks.py` | `e18d31912d5539587ccf23194537576e23052ddcd6474f6751508466382a55ca` |
| `engine.py` | `b9bee17f88c8fdd37fa2a0e223088e734189f3c9da62c00be39d7e1b2dd9d28a` |
| `models.py` | `11237859b0a18e9645086f641094591eb0129efeebb9b819da44e8ebb155a036` |
| `train_grpo.py` | `ebbfc35deffc9b5590822b08e22a11fd4aba547b3bb0ef785fbccb00c90ecc87` |
| `evaluate.py` | `457b2aed1c904cd90f28d3e791d591e3064b3cb1950ae89a415a65f5eb932493` |
| `gate0.py` | `770e35a8bcd74c2aa05c57b287f27f1bea84dabe5baa1a87575aacea4039f671` |
| `server_config_4b.yaml` | `f51f0c0ad4268c796e21ffd0b94effccd4ad9b0fd4780dc02226a68d2e67a746` |

## 软件与硬件

| 项 | 值 |
| --- | --- |
| Python | `3.11.10` |
| CANN | `9.1.0` |
| npu-smi | `26.1.1` |
| NPU | Ascend 910，训练与采样各使用一个逻辑设备 |
| PyTorch | `2.10.0+cpu` |
| torch-npu | `2.10.0.post7` |
| Transformers | `5.19.0` |
| PEFT | `0.22.0` |
| accelerate | `1.16.0` |
| vLLM Ascend | `0.32.0.dev0` |
| OpenFisca France | `176.1.10` |
| OpenFisca Core | `44.7.1` |
| NumPy | `2.2.6` |

## 关键命令

Fake Gate0：

```bash
python -m cookbook.rl.openfisca_tax_cases.gate0 \
  --fake-engine --cases 3 \
  --output output/gate0/fake-final.json
```

真实 OpenFisca Gate0：

```bash
python -m cookbook.rl.openfisca_tax_cases.gate0 \
  --cases 13 --seed-start 100001 \
  --output output/gate0/openfisca-final.json
```

训练：

```bash
python -m cookbook.rl.openfisca_tax_cases.train_grpo \
  --model-id Qwen/Qwen3.5-4B \
  --template-model-id /workspace/shared_assets/models/Qwen/Qwen3.5-4B \
  --train-count 256 --max-steps 4 \
  --num-generations 4 --max-turns 24 --max-tokens 768 \
  --temperature 1.1 --top-p 0.98 --seed 716 \
  --output-root output/grpo-4b-final
```

基线评测与最终 LoRA 评测只改变 `--adapter-path`，其余参数完全一致：

```bash
python -m cookbook.rl.openfisca_tax_cases.evaluate \
  --model-id Qwen/Qwen3.5-4B \
  --template-model-id /workspace/shared_assets/models/Qwen/Qwen3.5-4B \
  --adapter-path "" \
  --split dev --count 30 --max-turns 24 --max-tokens 768 \
  --output output/eval/baseline-dev30-final.json
```

```bash
python -m cookbook.rl.openfisca_tax_cases.evaluate \
  --model-id Qwen/Qwen3.5-4B \
  --template-model-id /workspace/shared_assets/models/Qwen/Qwen3.5-4B \
  --adapter-path twinkle://training_0ba78dcaeaee491d9d793209a5fd2d2c/weights/openfisca-tax-716-final \
  --split dev --count 30 --max-turns 24 --max-tokens 768 \
  --output output/eval/policy-final-dev30.json
```

评测行为每个案件写入稳定的 `group_key=seed`、`sample_index=0`、`group_attempt=0`，因此基线和训练后策略对同一案件派生相同采样种子。

## 产物映射

| 仓库文件 | 远端原始文件 |
| --- | --- |
| `validation_data/grpo-4b-multistep.jsonl` | `output/grpo-4b-final/training-metrics.jsonl` |
| `validation_data/baseline-dev30.json` | `output/eval/baseline-dev30-final.json` |
| `validation_data/policy-final-dev30.json` | `output/eval/policy-final-dev30.json` |
| `validation_data/gate0-fake.json` | `output/gate0/fake-final.json` |
| `validation_data/gate0-openfisca.json` | `output/gate0/openfisca-final.json` |
