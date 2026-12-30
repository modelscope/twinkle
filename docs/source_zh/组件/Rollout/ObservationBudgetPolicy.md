# ObservationBudgetPolicy（长程观测槽位预算折叠策略）

`ObservationBudgetPolicy` 是 `MultiTurnRollout` 的一项可选观测管理策略，用于**在固定训练上下文预算下训练长程、大工具输出的 Agent 任务**。

## 背景与问题

多轮工具任务中，上下文 token 的大头往往不是模型输出，而是工具返回（查询结果、日志、文件内容、配置快照）。默认的 `MultiTurnRollout` 在上下文塞不下时（`ledger.observe(...)` 返回 `False`）会直接把 episode 标记为 `truncated=True` 并终止。而环境层的 `truncate_observation` 只是固定的 32KiB 字符前缀切片：既不按 token 计量，也不感知账本剩余预算和后续轮数。

因此，在 16k 或 32k 训练窗口下运行需要 20–40 轮工具交互的长程任务时，原生路径经常在中途截断失败，模型只能在前几轮残缺轨迹上训练。

## 核心机制：到达即折叠 + 槽位预算

策略在工具观测**写入账本之前**（模型读到它之前）对过长观测进行压缩：

1. **平滑变速槽位预算（`Smooth Variable-Speed Slot Budget`）**：
   为避免“前期完全直通放量、后期预算不足被迫重剪”造成的上下文分布突变，策略在工具循环中按已完成轮数 `turns_completed` 采用连续平滑的指数衰减槽位上限：
   `soft_cap = max(120, max_obs_tokens × exp(-0.08 × turns_completed))`。
   观测槽位同时受本轮物理剩余空间约束（为本轮后续模型生成完整预留 `turn_budget` 与安全余量）。当本轮原始观测总长度不超过目标槽位总额时原样直通；需要压缩时使用**水位填充（Water-Filling）**在各观测间分配槽位（`soft_cap` 作单观测公平上限，短观测富余额度让渡给长观测），保证整条轨迹的上下文增长与观测压缩比例随轮次平滑连续变化。在未提供上下文预算（`max_tokens=None`）的调用下，槽位直接以 `max_obs_tokens` 为上界。
2. **结构化事实折叠（`Structured Folding`）**：
   - JSON / JSONL：递归拆分为自描述的条目块（大数组拆成逐行记录，避免整包因超预算被整块丢弃），保证每条记录携带自己的键名；
   - 普通文本 / 日志 / 表格：切分过长物理行，按归一化模板签名合并高度重复的心跳/轮询行（保留少量代表行并附省略计数说明）；
   - 优先级评分：按错误/异常关键词、约束/策略关键词、ID/哈希/数值字段、用户 `pinned_keys` 以及与近期对话/工具参数（`context_hint`）匹配的实体进行优先级打分；按显著性优先级顺序拼装保留片段（对 `Error:` 开头的失败观测强制保留原始首行在最前，兼容 `is_error_observation` 判定），末尾附简短的折叠标记。
   - **严格 token 硬预算**：所有候选文本均以 tokenizer 真实编码长度为准；若因拼接分隔符超预算，逐项剔除最低优先级片段，最后以二分字符前缀搜索兜底，保证输出 token 数不超过槽位预算。
3. **零历史改写、GRPO 零改动**：
   只折叠尚未入账的新观测，绝不改写已生成的历史 token。因此模型下一轮生成时的上下文前缀与训练 forward 时的前缀**逐 token 一致**，所有 assistant turn 均可正常监督（`labels` / `completion_mask` / `rollout_logps` 原生对齐），`GRPOAdvantage` 与 `GRPOLoss` 公式完全不变。
4. **并发与故障安全**：
   策略 dataclass 为 `frozen` 且无内部可变状态，可在 `concurrency` 并发 episode 间共享；策略执行出现异常时自动 `fail-open` 回退到原始观测，不会使训练崩溃。

## 使用方法

```python
from twinkle_agentic.rollout import MultiTurnRollout, ObservationBudgetPolicy

rollout = MultiTurnRollout(
    sampler=sampler,
    template=template,          # template.max_length 即上下文窗口预算
    env=my_tool_env,
    max_turns=16,
    observation_policy=ObservationBudgetPolicy(
        max_obs_tokens=1400,               # 触发压缩时的单观测槽位上限
        pinned_keys=(),                    # 可选：业务特定需优先保留的字段关键词
    ),
)
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `max_obs_tokens` | `1200` | 轨迹起始的单观测槽位基准预算（token 数），运行中按内部平滑衰减曲线逐轮调整。 |
| `pinned_keys` | `()` | 可选的关键词列表，命中的字段/行在折叠时获得最高保留优先级。 |

内部衰减系数（0.08/轮）与水位的最小槽位下限（120 token）为策略内置常量，不额外暴露配置旋钮。

默认 `observation_policy=None` 时，`MultiTurnRollout` 的行为与未引入该策略完全逐字节一致。

## 适用边界

- **适用场景**：长程（十几到几十轮）、工具返回体积大、受固定上下文预算限制的多轮 Agentic RL 训练（如跨分片数据审计、多服务运维排障、20 跳顺序路由诊断 `chain_diagnosis`）。
- **不适用场景**：轮次少或工具返回很短的简单任务（此时策略几乎不触发）；需要逐字检索历史任意细粒度原文的精确比对任务（折叠是有损压缩，应配合合理 `max_obs_tokens` 控制压缩比）。策略仅作用于常规工具循环 `_tool_step`；未配置 `template` 的纯消息模式自动跳过。


## 与 GRPO 配合的验证结论（`chain_diagnosis`）

- 在 20 跳强顺序路由任务（16k 上下文窗口）上，原生 rollout 平均约 7 轮即因上下文溢出终止，held-out 截断率 100%、严格全对 `pass@1` 为 0%，且组内奖励退化使 GRPO 优势接近全零；启用 `ObservationBudgetPolicy` 后平均轮数达到约 21 轮、held-out 截断率 0%，为 GRPO 提供非零组内对比信号。
- 配套可复现环境与命令见 `cookbook/rl/observation_budget/README.md`。策略只作用于 rollout 观测槽位，与具体奖励函数、优势函数和损失函数解耦。
