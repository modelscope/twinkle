# OpenFisca 税福利案件环境

本示例在 Twinkle `dev-swift-v5` 上提供一个面向 Agentic RL 的多轮税福利案件环境。策略需要读取材料、补件询问、维护事实账本、查询规则依赖、隔离反事实模拟、判断资格，最后带证据一次性提交。隐藏验证器使用同一固定版本的 OpenFisca 独立重算，并对事实完整性、变量、期间、数值、资格、证据和模拟分支逐项检查。

这是新环境和新训练场景示例，不修改 Twinkle 核心算法。OpenFisca France 仅作为可选第三方规则引擎加载。

## 任务形态

每个案件包含 8 个事实字段和 5 个目标变量中的 1 个：

| 目标变量 | 实体 | 期间 | 输出 |
| --- | --- | --- | --- |
| `rsa` | `famille` | `2025-01` | 月度补助与资格 |
| `af` | `famille` | `2025-01` | 家庭津贴与资格 |
| `aide_logement` | `famille` | `2025-01` | 住房补助与资格 |
| `revenu_disponible` | `menage` | `2025` | 年度可支配收入 |
| `niveau_de_vie` | `menage` | `2025` | 年度生活水平 |

环境提供 11 个语义工具：

`get_case_status`、`list_case_documents`、`read_case_document`、`ask_filer`、`set_case_fact`、`query_variable`、`inspect_dependencies`、`read_parameter`、`simulate_counterfactual`、`check_eligibility`、`submit_case`。

案件材料由固定种子确定性合成。部分材料故意包含历史工资冲突；真正缺失的事实只能通过 `ask_filer` 补件后以 `FILER-RESPONSE` 来源写入。反事实覆盖只存在于隔离分支，不写回主案件。

## 奖励结构

环境在长轨迹中提供一次性阶段奖励，帮助策略跨越“读材料、写事实、查依赖、模拟、判断资格”的稀疏过程：

| 阶段 | 奖励 |
| --- | ---: |
| 首次读取任意案件材料 | `0.05` |
| 首次补件询问 | `0.05` |
| 每条首次写入的必要事实 | `0.025` |
| 首次查询目标变量 | `0.025` |
| 首次查询变量依赖 | `0.025` |
| 首次隔离反事实模拟 | `0.10` |
| 首次资格检查 | `0.10` |

重复调用同一 milestone 不重复计奖。完整 RSA 案件有 8 条必要事实，阶段奖励合计 `0.55`，首次成功提交再补 `0.45`，episode reward 恰为 `1.0`；AF 案件只有 3 条必要事实，阶段奖励合计 `0.425`，成功提交补 `0.575`。失败提交的总奖励不会超过已获得的阶段奖励，最终是否通过始终由隐藏 verifier 的七项检查决定。

## 安装

建议在独立 Python 3.11 环境中安装，避免规则引擎依赖影响已有训练环境。

```bash
python -m venv .venv-openfisca
source .venv-openfisca/bin/activate
pip install -e . --no-deps
pip install -e twinkle_cs/client
pip install -r cookbook/rl/openfisca_tax_cases/requirements.txt
```

OpenFisca France 使用 AGPL-3.0。使用或分发规则、派生结果前，请先阅读 [THIRD_PARTY_NOTICES_zh.md](THIRD_PARTY_NOTICES_zh.md)。

## 一、CPU 语义门禁

先用假引擎验证工具链、重复提交锁、证据链和反事实隔离：

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/twinkle_cs/client/src:$PWD/twinkle_cs/server/src"
python -m cookbook.rl.openfisca_tax_cases.gate0 \
  --fake-engine --cases 3 \
  --output output/openfisca-tax-cases/gate0-fake.json
```

再跑真实法国规则：

```bash
python -m cookbook.rl.openfisca_tax_cases.gate0 \
  --cases 13 --seed-start 100001 \
  --output output/openfisca-tax-cases/gate0-openfisca.json
```

通过标准：

- 参考解通过率为 `1.0`，环境 reward 全部为 `1.0`；
- 11 个工具均被参考解实际调用，公开参数读取返回 `18.0`；
- 数值误差不超过 `0.01` 欧元；
- 错误期间、错误数值、错误证据、错误分支全部拒绝；
- 提交后事实写入被锁定；
- 重复提交不会重复计奖。

## 二、GRPO 训练

4B 服务可直接复用示例配置启动：

```bash
MODEL_PATH=/path/to/Qwen3.5-4B \
SERVER_CONFIG="$PWD/cookbook/rl/openfisca_tax_cases/server_config_4b.yaml" \
ASCEND_RT_VISIBLE_DEVICES=0 \
bash cookbook/rl/openfisca_tax_cases/run_smoke_server.sh
```

只读 smoke test：

```bash
python -m cookbook.rl.openfisca_tax_cases.train_grpo \
  --model-id Qwen/Qwen3-0.6B \
  --template-model-id /path/to/Qwen3-0.6B \
  --template-name Template \
  --train-count 16 --max-steps 1 \
  --num-generations 4 --max-turns 8 --max-tokens 512 \
  --temperature 1.1 --top-p 0.98 \
  --output-root output/openfisca-tax-cases/smoke
```

正式实验：

```bash
python -m cookbook.rl.openfisca_tax_cases.train_grpo \
  --model-id Qwen/Qwen3.5-4B \
  --template-model-id /path/to/Qwen3.5-4B \
  --train-count 1024 --max-steps 60 \
  --num-generations 4 --max-turns 24 --max-tokens 768 \
  --temperature 1.1 --top-p 0.98 \
  --output-root output/openfisca-tax-cases/qwen35-4b-grpo
```

训练脚本会把每步奖励均值、标准差、通过率、回答长度、优势统计、模型指标和 checkpoint 写入：

`output/openfisca-tax-cases/<run>/training-metrics.jsonl`

训练不会按 `truncated` 丢弃整条轨迹：未完成但仍带有阶段奖励的轨迹会作为组内负样本参与 GRPO。某批组内奖励完全相同时，优势为零，该批记为 `"skipped": "zero_advantage"`，不会执行无意义更新。JSONL 同时记录 `truncated_rate`、`mean_turns`、奖励统计和最终 driver 计数。正式报告应同时包含训练曲线和验证集曲线，不能只报告 loss。

4B 全参数激活较占显存，训练脚本在每个 GRPO 组上保留 4 条轨迹，但通过
`micro_batch_size=1` 逐条累积梯度。4B 服务配置同时把请求级 token 上限设为
`32768`；单条轨迹上下文仍限制在 `8192`。NPU 上的 Adam 显式设置
`foreach=False`，避开当前 CANN 版本在 foreach `lerp_` 更新上的内核错误。
随机种子传给 `MultiTurnRollout(seed=...)`，由 Twinkle 按组和样本序号派生；
不要把它只写进 `SamplingParams.seed`，否则同组 4 条轨迹可能完全相同。
8 样本组训练时，客户端会把 OpenMP/MKL/OpenBLAS 线程数限制为 1，避免
多轨迹环境校验线程叠加触发系统线程配额。

`max_steps` 表示目标优化更新次数。零优势组会被记录并跳过，但不会消耗优化步数；
数据耗尽或完成目标更新数时训练结束，最终 JSONL 会明确记录实际
`optimizer_steps`。

示例的逐步 checkpoint 只保存 LoRA 策略权重，不持久化 Adam state；这是因为
当前 CANN + accelerate 组合在保存并继续复用 Adam 状态时可能触发 `lerp_`
内核错误。训练过程本身仍连续使用内存中的优化器状态。

达到固定优化更新预算时，driver 可能仍持有预取中的轨迹。训练脚本会先给
`StreamingDriver.close` 最多 300 秒完成停止和回收，再退出资源作用域，
避免权重已保存但进程仍因通用 30 秒清理超时报告失败。

训练结束后，日志会打印最终 LoRA 的 `twinkle://` 路径。将该路径用于评测。

## 三、基线与训练后评测

基线模型（不加载 LoRA）：

```bash
python -m cookbook.rl.openfisca_tax_cases.evaluate \
  --model-id Qwen/Qwen3.5-4B \
  --template-model-id /path/to/Qwen3.5-4B \
  --adapter-path "" \
  --split dev --count 30 --max-turns 24 --max-tokens 768 \
  --output output/openfisca-tax-cases/eval-baseline-dev.json
```

训练后模型：

```bash
python -m cookbook.rl.openfisca_tax_cases.evaluate \
  --model-id Qwen/Qwen3.5-4B \
  --template-model-id /path/to/Qwen3.5-4B \
  --adapter-path 'twinkle://<training-run-id>/weights/openfisca-tax-716-final' \
  --split dev --count 30 --max-turns 24 --max-tokens 768 \
  --output output/openfisca-tax-cases/eval-policy-dev.json
```

验收报告至少应给出：

| 指标 | 含义 |
| --- | --- |
| `mean_reward` | 平均案件得分，满分 1 |
| `pass_rate` | 七项检查全部通过的比例 |
| `avg_turns` | 平均工具轮数 |
| `truncated_rate` | 因长度或轮数耗尽而未完成的轨迹比例 |
| `failure_counts` | `numeric_correct`、`evidence_complete` 等逐项失败计数 |
| `episodes` | 每个开发种子的目标变量、停止原因、失败检查和验证器原因 |

评测种子与训练种子分离：训练从 `100000`，开发从 `200000`，测试从 `300000` 开始。

## 四、关键边界

- `submit_case` 是终局动作，提交后除状态查询和重复提交外全部锁定。
- 阶段奖励按 milestone 去重；读取同一材料、重复查询或重复写同一事实不会刷分。
- `set_case_fact` 必须同时满足来源已读、来源合法和值与当前材料真值一致；合法文档 ID 配伪造值会直接拒绝。
- `evidence_ids` 必须与案件事实账本来源精确一致，不能多报或漏报。
- `simulate_counterfactual` 只返回隔离分支；最终提交分支必须匹配主事实摘要且不能带覆盖项。
- `rsa`、`af`、`aide_logement` 的资格定义为重算金额大于阈值 `0.01` 欧元。
- 收入类目标没有补助资格语义，但必须显式提交 `eligible=false`；缺失或 `true` 都不通过验证。
- 环境只加载一次法国规则系统，单进程内计算串行加锁，保证确定性。

## 五、文件

| 文件 | 作用 |
| --- | --- |
| `environment.py` | Twinkle `Env`、工具 schema、会话状态和提交锁 |
| `engine.py` | 固定 OpenFisca France 适配器与 FakeEngine |
| `tasks.py` | 确定性案件生成、材料冲突、`TaskRows` |
| `verifier.py` | 隐藏重算与七项检查 |
| `reward.py` | 把终端环境奖励暴露为 ORM |
| `gate0.py` | 无模型 CPU 语义门禁 |
| `train_grpo.py` | LoRA + GRPO 训练、曲线记录和 checkpoint |
| `evaluate.py` | 基线/训练后 adapter 评测与失败检查诊断 |
| `PR_AUDIT_zh.md` | 上游能力、活跃 PR、参数和评奖维度审计 |
| `RUN_MANIFEST_zh.md` | 代码哈希、软件硬件版本和精确复现命令 |

完整设计见 [DESIGN_zh.md](DESIGN_zh.md)，数据边界见 [DATA_CARD_zh.md](DATA_CARD_zh.md)，
实验与验收数据见 [RESULTS_zh.md](RESULTS_zh.md)。
