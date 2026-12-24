# ObservationBudgetPolicy 长程 Agentic GRPO 示例

本目录演示如何使用 `ObservationBudgetPolicy` 在**固定 16k 训练上下文预算**下训练长程多工具任务（Qwen3-4B-Instruct-2507，原生 `<tool_call>` 格式，`GRPOAdvantage` + `GRPOLoss` 原样不动）。

## 目录文件

- `long_horizon_tasks.py`：三个离线可复现的长程业务任务族（基于 `LocalEnv` 会话隔离，零外部服务器）：
  1. **`shard_audit`（跨分片数据审计修正）**：审计 9 个分片，每个分片 `query_shard` 返回 80 条 JSON 交易记录（实测每条约 4,680 Qwen token），9 个分片原始观测合计约 4.2 万 token——在 16k 上下文下原生 rollout 若并发拉取 9 个分片会在单轮一次性撑爆被截断。模型需找出全部 `needs_review` 记录并提交精确的 `{tx_id: expected_adjustment}` 字典。训练奖励为精确率-召回率平衡的连续部分分，held-out 主指标为全部约 60 条键值精确匹配的严格 `pass@1`（训练使用部分分提供平滑信号）。
  2. **`svc_triage`（多服务配置与日志排障）**：排查 9 个服务，每个 `inspect_service` 返回约 4,000 token 的日志/配置包，诊断 `policy_mismatch` 记录并计算差值 `delta = required_value - current_value` 后通过 `apply_param_fix` 修正（日志含干扰 ERROR 行），最后 `submit_config` 提交。训练用部分分 reward，held-out 报告严格全对 `pass@1`。
  3. **`chain_diagnosis`（20 跳强顺序数据路由）**：模型第 1 步用 `bootstrap` 调 `route_alpha` 获取 hop 0 上下文，之后每一跳必须在当前观测的 5 条 `edges` 中选出唯一 `priority == "high"` 且 `status == "active"` 的边，按 `signal` 选择 `route_alpha/route_beta/route_gamma` 并传入该边 `next_token`；拿到 hop 19 后调用 `finish_chain`。由于下一跳 token 只出现在上一跳观测里，模型无法并发一次查完，必须进行约 20 次顺序工具调用。原始观测约 2,280 token/跳（含大量重复健康日志干扰），20 跳原生观测在 16k 窗口下必在中途截断。训练奖励为每跳规则准确率 `hop_acc`（平滑可学），held-out 同时报告严格 20 跳全对 `pass@1` 与 `hop_acc`。
  - 任务数据由 `batch_id` 经 SHA-256 确定性派生，环境侧与打分侧不共享可变状态；训练集（`TR-*`）与 held-out 集（`EV-*`，索引 `500000+`）严格不相交。
- `observation_budget_grpo.py`：配套 Gate 0 与 GRPO 训练/评测脚本，支持 3 个臂（另提供 `rollout_gate0` 免训练模式）：
  - `std`：原生基线（`observation_policy=None`，不截断观测，上下文满即终止 episode）；
  - `fold`：正式方案（`ObservationBudgetPolicy`）；
  - `head_tail`：消融对照基线（与 `fold` 相同的槽位预算、相同的不截断逻辑，但只用“头一半 + 尾一半”的字符串切掉中段，不保留关键事实——证明收益来自结构化折叠而非单纯缩短文本）；
  - `--mode rollout_gate0` 同时评估上述三臂的未训练冻结基座 rollout 表现，用于上正式训练前标定。

## 运行环境准备（Ascend NPU 参考）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH=/path/to/twinkle/src:/path/to/twinkle/twinkle_cs/client/src:/path/to/twinkle/twinkle_cs/server/src:$PYTHONPATH
export PYTHONIOENCODING=utf-8
cd cookbook/rl/observation_budget
```

## 1. 运行冻结基座 Gate 0（单卡约 5–10 分钟）

无需加载训练模型，直接在 vLLM 上对比三臂在未见任务上的基座表现：

```bash
python observation_budget_grpo.py   --mode rollout_gate0 --family shard_audit --gate0-tasks 12   --context-budget 16384 --max-obs-tokens 1400   --output-dir ./results/gate0_shard
python observation_budget_grpo.py   --mode rollout_gate0 --family svc_triage --gate0-tasks 12   --context-budget 16384 --max-obs-tokens 1400   --output-dir ./results/gate0_svc
```

输出 `gate0_summary.json` 包含三臂的 `pass_at_1`（严格全对率）、`mean_partial_reward`、`truncation_rate`（截断率）、`nondegenerate_group_rate`（组内 reward 非退化比例）、`mean_supervised_tokens`。

## 2. 运行完整 GRPO 训练与 held-out 评测（双卡：policy 卡 0 + vLLM 卡 1）

```bash
for arm in std fold; do
  for seed in 42 43 44; do
    python observation_budget_grpo.py       --mode train --arm $arm --family shard_audit --seed $seed       --steps 30 --prompts-per-step 4 --num-generations 4       --micro-batch-size 1 --context-budget 16384 --eval-size 32 --eval-steps 5       --output-dir ./results/shard_${arm}_seed${seed}
  done
done
```

每个输出目录包含：
- `metrics.jsonl`：每步训练 reward、严格 pass 率、组内非退化率、上下文截断率、平均轮数、监督 token 数、loss、rollout/训练耗时；
- `eval.jsonl`：固定 held-out 集（与训练集 `TR-*` 不相交的 `EV-500000+`）在 step 0、每 `eval_steps` 及末步的贪心（`temperature=0.0`）评测指标：`eval_pass_at_1`、`eval_partial_reward`（`chain_diagnosis` 中即 `eval_hop_acc`）、`eval_mean_turns` 与 `eval_trunc_rate`。
- `summary.json`：该臂汇总结果。

## 3. 课题验证场景 `chain_diagnosis` 的标准复现协议（A3 实测协议）

以下命令与本 PR 在 Ascend A3（Qwen3-4B-Instruct-2507、LoRA r16、双卡 policy+vLLM）上使用的协议完全一致：

```bash
# Gate 0（可选）：冻结基座快速标定三臂表现
python observation_budget_grpo.py --mode rollout_gate0 --family chain_diagnosis \
  --gate0-tasks 8 --max-turns 24 --turn-max-tokens 512 --context-budget 16384 \
  --max-obs-tokens 1200 --gate0-arms std,fold,head_tail --output-dir ./results/chain_g0

# 正式 12 步 GRPO 对比：std（原生基线）、head_tail（头尾截断训练基线）、fold（Ours）
for arm in std head_tail fold; do
  for seed in 42 43 44; do
    python observation_budget_grpo.py --mode train --arm $arm --family chain_diagnosis --seed $seed \
      --steps 12 --eval-steps 4 --eval-size 24 --learning-rate 5e-5 \
      --max-turns 24 --turn-max-tokens 512 --context-budget 16384 --max-obs-tokens 1200 \
      --prompts-per-step 4 --num-generations 4 --micro-batch-size 1 \
      --output-dir ./results/chain_${arm}_s${seed}
  done
done
```

五臂归因口径：不单独跑冻结模型实验——每个臂 step 0 的 `eval.jsonl` 记录就是“该观测策略 + 冻结基座”的指标（如原生冻结基线取 `std` step 0，`fold` 冻结基线取 `fold` step 0），末步 `eval.jsonl` 是“该策略 + GRPO 训练后”的指标，从而把**训练净增量（step 12 − step 0）**与**相对现有实现的提升**完全拆开。

> 实际 A3 完整实测数据表与曲线图见课题验收报告。


## 4. 真实公开工具语料的事实保留率基准（纯 CPU，不占 NPU）

为验证折叠策略不是只对合成训练任务有效，`observation_retention_bench.py` 用公开真实工具输出（LogHub HDFS 真实日志、GitHub 真实 Issue JSON、真实 Python Traceback）按客观字段规则设定目标事实，在 200/400/800/1200 token 槽位预算下对比四个方法的事实召回率（预算合规率均为 100%）：

```bash
# 在线拉取公开真实语料（自动缓存）并用本地 Qwen3 tokenizer 运行
python observation_retention_bench.py --cache ./public_corpus_cache.json \
  --model-id /path/to/Qwen3-4B-Instruct-2507 --output-dir ./retention_results
```

在 Qwen3-4B-Instruct-2507 tokenizer 上的实测要点（详细表格见课题验收报告）：
- 真实 Traceback 根因行召回（800 token 槽位）：Ours 默认 **65.28%**，同槽位头尾截断 **20.49%**、纯前缀截断 **40.62%**；
- HDFS WARN 日志召回（带自然查询 `context_hint`，800 token 槽位）：Ours **35.14%**，头尾截断 **7.14%**；
- GitHub Issue JSON 按标签筛选召回（带 `context_hint`，1200 token 槽位）：Ours **50.00%**，纯前缀截断 **30.83%**、头尾截断 **28.33%**；
- 边界说明：对纯 WARN 行若不传 `context_hint`（查询意图）时，极小预算（200 token）下默认启发式召回较低——`context_hint` 能把查询中的关键词（级别、标签、组件名）传给策略，在实际 `MultiTurnRollout` 中该上下文默认来自模型最近的工具调用与回复内容。
