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
| `environment.py` | `db109d2b46324c175524eb2c79082b9e76bf3c9c3273cfab2904ae186b5b4072` |
| `verifier.py` | `71e527750d0151db47576efbf0a0d1e58c3a8b9ab204ad1e39b5186cd350662e` |
| `tasks.py` | `e18d31912d5539587ccf23194537576e23052ddcd6474f6751508466382a55ca` |
| `engine.py` | `9cf1b61446a7e1676e138500346055d14711cea1bb0bbcd0e7c1981f1d5ff162` |
| `models.py` | `11237859b0a18e9645086f641094591eb0129efeebb9b819da44e8ebb155a036` |
| `train_grpo.py` | `f76895d3dc191011b4730ba0d2f5a04d91fa78af8008cb7824df967795475023` |
| `evaluate.py` | `edfdeadc812265eeee4a59b1f6a5f2c17be10e32d7581f7424439ae3c683b7f1` |
| `gate0.py` | `0f224f041d4f186bc80b7b84a53305f67b565d8ae58244cd3c19aa2099fb9895` |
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
