# StepReturn 多轮异步训练示例

本示例运行下面的原生异步链路：

```text
MultiTurnRollout
  -> TransferQueue
  -> AdvantageWorker（StepReturnAdvantage）
  -> TrainerWorker（GRPOLoss + optimizer step）
```

示例使用真实 Ray、TransferQueue 和 vLLM 接口，不是单进程模拟。运行前需要安装
Twinkle 的 `async-rl` 依赖，并准备与硬件匹配的 vLLM；NPU 环境还需要对应的
vllm-ascend 和 CANN。本示例不依赖 Qwen3/vLLM 权重补丁。

## 示例任务

`train_smoke.jsonl` 包含两个三步算术任务。每个 prompt 生成两个 sample：

1. 第一次 `calc` 调用提交 `A*B`；
2. 第二次 `calc` 调用提交 `C*D`；
3. 第三次生成不调用工具，输出最终的 `\boxed{A*B+C*D}`。

前两次工具调用各产生一个 step reward。最终答案由
`GSM8KAccuracyReward` 产生 terminal reward。工具 observation 只返回 `done`，
不会把正误标签泄露给模型。

## 启动

在仓库根目录执行：

```bash
export MODEL_ID=/absolute/path/to/model
export OUTPUT_DIR=/absolute/path/to/output
bash cookbook/rl/async_rl/step_return/run_step_return.sh
```

默认数据集：

```text
cookbook/rl/async_rl/step_return/train_smoke.jsonl
```

可以替换为同格式数据：

```bash
export STEP_RETURN_DATASET_ID=/absolute/path/to/train.jsonl
bash cookbook/rl/async_rl/step_return/run_step_return.sh
```

脚本仅在指定地址没有可用 Ray 集群时启动新集群，不会执行 `ray stop`，也不会清理
已有任务。

## opt-in 配置

StepReturn 需要同时满足以下配置：

```yaml
multi_turn:
  factory:
    class_path: cookbook.rl.async_rl.step_return.arithmetic_agent.make_episode

lora_contexts:
  - advantage:
      type: StepReturnAdvantage
      scale: group
      gamma: 1.0
    rollout:
      track_step_returns: true
```

`track_step_returns` 默认是 `false`。关闭时 trajectory 不写
`step_rewards`、`turn_token_counts`、`turn_spans` 或 `step_credit_valid`，
TransferQueue schema 和普通 GRPO 行为保持不变。

多 context 配置中，StepReturn context 显式打开上述字段；其他 context 保持
`track_step_returns: false`。即使同一个多轮 factory 被共享，非 StepReturn
context 的 step-return 字段也会在写入 TransferQueue 前被移除。

## 与 GRPO 对照

使用同一模型、数据、多轮 factory 和采样参数，将 context 改成：

```yaml
advantage:
  type: GRPOAdvantage
  scale: group

rollout:
  track_step_returns: false
```

这样使用 terminal-only GRPO。两种配置应分别使用独立的 `OUTPUT_DIR`，比较固定基线
上的 held-out 曲线，而不是只比较训练 reward 或 optimizer step 数。

本示例只说明如何运行和对照，不承诺 StepReturn 在所有任务或单次运行中稳定提升。

## fail-closed 条件

以下情况会直接报错并停止对应训练：

- `StepReturnAdvantage` 没有配置 `multi_turn.factory.class_path`；
- `allow_partial_rollout=true`；
- StepReturn context 没有显式设置 `track_step_returns: true`；
- 非 StepReturn context 错误打开了 `track_step_returns`；
- trajectory 缺少 `step_rewards`、`turn_token_counts`、`turn_spans` 或
  `step_credit_valid`；
- `step_credit_valid` 不是显式 `True`；
- action span 与实际采样 token 不一致，或 trainable token 数无法覆盖这些 span。

环境返回 `done=True` 时，rollout 会先追加当前 turn 的 observation 和 reward，
然后立即结束，不再执行下一次 generation。终止原因写为
`tool_stop=environment_done`。

## 输出

默认输出位置：

| 输出 | 路径 |
|---|---|
| metrics | `${OUTPUT_DIR}/metrics.jsonl` |
| summary | `${OUTPUT_DIR}/summary.json` |
| rollout JSONL | `${OUTPUT_DIR}/rollouts/` |
| LoRA checkpoint | `${OUTPUT_DIR}/async-arithmetic_lora-v1/` |

默认一个 partition 有两个 prompt group、四个 sample，`mini_batch_size=2`，因此
会有两个 optimizer step。
