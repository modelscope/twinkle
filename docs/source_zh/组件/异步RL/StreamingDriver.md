
# StreamingDriver

`StreamingDriver` 让采样与训练重叠：后台线程持续把 prompt 行提交给 `MultiTurnRollout`、推进一步、给完成的 episode 打分，整组就绪后按 `batch_size` 凑成一批交给训练循环；训练一批时其余 episode 继续在途。

```python
from twinkle_agentic.async_rl import StreamingDriver

driver = StreamingDriver(
    dataloader, rollout,
    batch_size=64, num_generations=8,
    max_staleness=1, sync_interval=1, checkpoint_manager=ckpt_manager,
    orms=[acc_reward], orm_names=['acc'],
)
for rows, facts in driver:
    ...                                  # 训练一批；rows 是轨迹，facts 是与 rows 对齐的轻量信息
    ckpt_manager.sync_weights()          # 新策略版本
driver.close()
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `dataloader` | 产出 prompt 行批次的可迭代对象，读 `num_epochs` 遍 |
| `rollout` | `MultiTurnRollout`，driver 调它的 `step` 推进 episode |
| `batch_size` | 每批行数，须是 `num_generations` 的整数倍 |
| `num_generations` | 每个 prompt 行的 episode 数（一个组） |
| `num_epochs` | 遍数，小数也读完整一遍 |
| `max_steps` | 交付多少批后停止；`None` 直到数据耗尽 |
| `max_staleness` | 交付的组最多落后当前策略多少个版本 |
| `sync_interval` | 两次权重同步之间训练的批数 |
| `checkpoint_manager` | `version()` 即策略版本；不传时版本按交付批数除以 `sync_interval` 计，只用于控制准入，不丢弃 |
| `orms` / `orm_names` | 结果打分器 `scorer([traj]) -> [score]`，每个完成的 episode 调用一次；`orm_names` 是 `facts['scores'][i]['rewards']['orm']` 里的键名，不传按位置命名 `orm_0`、`orm_1` |
| `prms` / `prm_names` | 过程打分器，在每个关闭的 segment 上对当前轨迹调用；结果在 `facts['scores'][i]['prm_segments']` |
| `prm_segment` | `prm_segment(sample, traj) -> bool`，刚结束的 step 是否关闭一个 PRM segment；默认每步都关闭，最后一步总是关闭 |
| `on_step` | `on_step(sample, prm_scores) -> bool`，拿到 segment 分数后调用，返回 `False` 停止该 episode（按失败丢弃）；需要传 `prms` |
| `on_sample` | `on_sample(sample) -> Optional[bool]`，每个已打分的 episode 调用，返回 `False` 丢弃 |
| `on_group` | `on_group(row, samples, attempt) -> list[traj]`，每个完整的组调用一次，见下文 |
| `max_group_regenerations` | 一个组允许被替换（`on_group` 或补齐缺失成员）的次数，用尽后按原样接受，不完整则丢弃 |
| `cluster_adapter` | `ClusterAdapter`，见 [ClusterAdapter](ClusterAdapter.md) |
| `max_no_slot_wait` | 一个成员因环境池满而重试的墙钟上限（秒），默认 1800；超过后整组丢弃 |
| `streaming` | 是否把同一个目标 optimizer step 拆成多个完整组 chunk；默认 `False`，见下文“多分块流式 GRPO” |

## 迭代

一个 driver 只能迭代一次，每次产出 `(rows, facts)`：

- `rows`：轨迹，原样传递（Ray 下是引用），driver 不打开它。`segment_policy='collect'` 下一个 episode 可以是多行。
- `facts`：按行对齐的轻量字段：`num_rows`、`episode_ids`、`prompt_lengths`、`response_lengths`、`response_length_min` / `_max` / `_sum`、`policy_versions`、`truncated`、`num_truncated`、`turns`、`version_spans`、`scores`。`scores[i]` 的 `rewards.orm` 是 `{orm名: float 或 None}`，带基线时还有 `rewards.baseline`，有 PRM 时还有 `prm_segments = {'end_turns': [...], 'scores': {prm名: [...]}}`。judge 没给出结果记 `None`，不是 0。rollout 写在轨迹上的 `rewards.env` / `rewards.check` 不进入 `facts`。

每次拉取确认上一批已被训练循环取走；训练一批时其余 episode 继续在途。有 `checkpoint_manager` 时，交付前按成员淘汰落后超过 `max_staleness` 个版本的 episode，并只补做这些槽位。

### 组的生命周期

1. 准入：`_live`（已准入未淘汰的成员数）不超过 `(max_staleness + 1) * sync_interval * batch_size` 时，从 dataloader 取下一行，为它提交 `num_generations` 个 episode。
2. 推进：后台线程对每个 episode 调 `rollout.step`；episode 结束后调 `orms` 打分，`on_sample` 返回 `False` 则丢弃。
3. 结算：组内没有未完成的成员时：有丢失成员且 `attempt < max_group_regenerations` 则只补做丢失的槽位（`regenerated` 计数）；否则 `on_group` 决定是否替换；最后进入就绪队列（`_accept`）。
4. 交付：凑够 `batch_size` 行后交给训练循环。

`on_group` 返回空列表接受该组；返回非基线轨迹（须恰好 `num_generations` 条，`user_data.sampling_params` 覆盖采样）且 `attempt < max_group_regenerations` 时用它替换整组重新采样，替换后的组再次经过 `on_group`；返回 `user_data.role='baseline'` 的轨迹时先运行基线，基线打分后写入各成员 `RolloutStatus.baseline`，再接受该组。只返回基线时不再允许替换。

### 环境池满

`rollout.step` 返回无空闲 session 时，该成员按 0.5 s 起步、上限 15 s 的指数退避加抖动重试，不消耗 `max_group_regenerations`；超过 `max_no_slot_wait` 整组丢弃（`no_slot_dropped`）。

### 停止条件

- `max_steps` 批已交付，或数据耗尽且无在途 episode：迭代结束。
- 连续 32 个 episode 失败，或最近 256 个 episode 中失败超过一半：后台线程抛错，下一次拉取时抛出。
- `close(timeout=30)`：停止在途 episode、关闭 rollout，返回最终 `stats()`；超时抛 `TimeoutError`，某些 episode 关闭失败抛 `BaseExceptionGroup`。再次调用 `close` 可确认收敛。

## 交接容量与权重发布

driver 负责准入、版本记账和已完成记录的交接；optimizer batch 大小与发布时机由训练配方决定，配方在自己的循环里请求发布（`checkpoint_manager.sync_weights()`）。driver 不传输权重，只读 `version()` 判断新鲜度。

在途容量由准入上界决定：`(max_staleness + 1) * sync_interval * batch_size` 行。每次交接恰好 `batch_size` 行（`num_generations` 的整数倍），完整且已打分的组保持连续，未完成或等待评分的组留在缓冲区。容量与交接大小没有各自的旋钮：要预留下一批生成工作就调 `max_staleness` / `sync_interval`，要改变每次交接的行数就调 `batch_size`。数据耗尽、无在途 episode 且无待结算组时迭代结束，不足一批的剩余行不交付。容量和交接大小都不放宽版本校验，交付前仍按 `max_staleness` 淘汰落后成员。

存在活跃 partial rollout 时，原地发布必须先暂停生成，完成权重同步后再恢复：`CheckpointEngineManager.sync_weights()` 传输前调 `sampler.pause_generation()`，并在 `finally` 中 `resume_generation()`。`pause_generation` 优先用引擎自带的暂停把在途请求冻结在原地，其次用引擎的 wait 模式，两者都不支持时用门控挡住新的 `sample` 调用并等待在途请求结束。增量同步路径由 `begin_delta_sync` / `publish_delta_sampler` 持有同一对操作；传输失败走 `fail_delta_sampler`，标记 sampler 不可用并中止在途请求，必须重启整个训练/rollout 作业才能重新 seed。暂停或传输失败都向上传播，不会无条件恢复生成。

`abort_all_inflight()` 只中断当前在途请求，不暂停采样器，新的提交照常受理，因此不能单独作为安全发布屏障。暂停、恢复、中断都声明为 `@remote_function(dispatch='all', collect='none', lazy_collect=False)`，对每个副本下发且不回收结果，因此不会被某次生成的结果收集挡住。`ClusterAdapter` 只做副本再平衡与设备借还（`adjust` / `lend` / `reclaim`），发布事务仍由配方和 checkpoint manager 负责。

## stats

`stats()` 返回运行计数：`admitted`、`dropped_stale`、`dropped_sample`、`dropped_group`、`episode_errors`、`stopped`、`regenerated`、`no_slot`、`no_slot_dropped`、`resumed_queries`，以及 `version`、`handed`、`inflight`、`live`、`ready_rows`、`train_idle_ratio`（上一批等待时间里采样侧造成的占比）。

## checkpoint

`state_dict(trained_rows)` / `load_state_dict(state)` 保存并恢复原始 query、dataloader 游标与已交付未确认的批次，见 [Agentic RL 训练恢复](DurableRolloutResume.md)。

## 多分块流式 GRPO

Agentic rollout 的长度和完成时间通常有长尾。默认模式必须等完整
`batch_size` 行到达后才开始训练，因此剩余组尚未生成时 trainer 会空转。
推荐通过 `StreamingGRPOTrainer` 使用该能力，由它统一处理 chunk 协议、全局归一化、
零优势跳过、异常回滚和 driver 提交：

```python
from twinkle_agentic.async_rl import StreamingDriver, StreamingGRPOTrainer

driver = StreamingDriver(
    dataloader,
    rollout,
    batch_size=64,
    num_generations=8,
    streaming=True,
)
trainer = StreamingGRPOTrainer(
    driver,
    model,
    advantage_fn,
    micro_batch_size=2,
    max_grad_norm=1.0,
)
for update in trainer:
    if update.updated:
        checkpoint_manager.sync_weights()
```

现有入口只增加一个布尔参数控制是否启用：

- `cookbook/client/async_rl/streaming_multi_turn_grpo.py`：`train(chunked_updates=True)`；
- `cookbook/client/async_rl/client_orchestrated_grpo.py`：`train(chunked_updates=True)`；
- `cookbook/rl/async_rl/durable_multi_turn_grpo.py`：沿用已有的 `--streaming` 开关。

默认值保持旧路径不变。入口在启用前调用
`model.streaming_unsupported_reason()`；若当前模型策略、loss 或梯度配置不支持，
会记录原因并自动降级为非分块路径。客户端与服务端需要同时包含本能力，以便使用
远程能力预检和事务取消接口。自定义训练循环可以直接使用底层
`StreamingDriver(streaming=True)`，但需要自行保证每个 chunk 的 advantage 是组内局部
计算，不能使用跨 chunk 的 batch 级归一化。

`streaming=True` 把同一个目标 optimizer step 拆成多个完整组 chunk：

- 每到达一个完整组，就立即做 forward/backward，不等待其他尚未完成的组；
- 目标组数较大时，至少等到约四分之一目标组就绪，避免 `1 + 剩余全部` 的
  极不对称 chunk；
- gradient 跨任意多个 chunk 累积；
- 完整目标 batch 齐备后，使用完整 step 的 valid-token 或 sequence 数统一归一化；
- 只在最终 chunk 执行一次 `clip_grad_and_step()`、权重发布和 checkpoint；
- 某个目标 step 的全部 advantage 都为零时，丢弃已累积的部分梯度并跳过 optimizer
  step，同时消费该目标 step 的组；
- 模型侧异常会调用 `model.cancel_streaming_update()` 丢弃本轮梯度，driver 侧异常会调用
  `driver.abort_streaming_step()` 把尚未提交的整组放回就绪队列；
- optimizer step 成功后，`StreamingGRPOTrainer` 调用 `driver.commit_streaming_step()`
  正式确认该目标 step；若消费者直接迭代底层 driver，下一次拉取会自动提交已完成的
  目标 step。

`StreamingGRPOTrainer` 每次只向训练循环产出一个 `StreamingUpdate`：
`optimizer_step`、合并后的目标 step `facts`、各 chunk 的 advantage 摘要以及
`updated` 标志。未完成的 chunk 不会泄漏给调用方。

每个 chunk 的 `facts` 还包含：

| 字段 | 含义 |
|---|---|
| `streaming` | 当前迭代来自流式目标 step |
| `streaming_final` | 是否是目标 step 的最后一个 chunk |
| `streaming_step` | 目标 optimizer step 序号 |
| `streaming_chunk` | 当前 step 内的 chunk 序号 |
| `streaming_chunk_groups` | 当前 chunk 包含的完整组数 |
| `streaming_step_groups` | 目标 step 的总组数 |
| `streaming_step_rows` | 到当前 chunk 为止交付的总行数 |
| `streaming_chunk_rows` | 当前 chunk 的行数 |

能力预检会检查以下条件并在不满足时自动降级：

- 模型需为 `TransformersModel` 路径，且 optimizer 已设置；
- 策略不得自行拥有 optimizer step（`strategy.owns_update_step()` 为假）；
- 需要外部多步累积时设置 `gradient_accumulation_steps=1`，分块事务已经承担本轮的
  chunk 累积；
- 当前 loss 必须显式声明支持跨 chunk 的 additive normalizer。

当前 loss 支持边界：

- 支持：标准 `GRPOLoss`、`PPOLoss`（其 seq-mean / token-mean 模式）、
  `CISPOLoss` / `DISLoss`、`OPSDLoss`、`DRGRPOLoss`、
  `BNPOLoss(token_mean_scope='global')`、`REALLoss(beta=0)`、`GeoMeanLoss(beta=0)`，
  以及沿用基础 sequence-mean 归约的兼容 GRPO 变体；
- 不支持：`ClipCovLoss` / `KLCovLoss` 这类依赖整批统计的 loss、Liger 融合 loss、
  `BNPOLoss(token_mean_scope='micro')`、带 KL 混合项的 `REALLoss(beta>0)` /
  `GeoMeanLoss(beta>0)`、带 SDAR 蒸馏项的 GRPO、FIPO，以及
  `top_entropy_quantile < 1` 或 advanced PPO token-mean 这类会改变有效 token mask 的
  配置；
- 同一个流式事务内 `loss_key` 与 `loss_weight` 必须保持一致，不能与普通延迟 backward
  事务混用。

其他使用边界：

- advantage 必须在完整组内局部计算；`GRPOAdvantage` 默认的 group scale 可直接使用，
  依赖整批统计的 batch scale / batch 级归一化不适用于分块执行；
- checkpoint 只能在 optimizer step 成功并提交后保存；`StreamingDriver.state_dict()`
  在未提交流式事务中会报错；训练中也不要在目标 step 完成前发布权重，driver 会检测
  policy version 在事务中途变化并拒绝继续；
- `cluster_adapter` 在等待下一个 chunk 时会自动 `lend()` 并在交付前 `reclaim()`；
- fp16 使用 `GradScaler` 时会在事务内校验 scale 未变化；bf16/fp32 不需要该检查；
- 如果流在目标 step 完成前结束，driver 会抛错，`StreamingGRPOTrainer` 会清理模型梯度
  并把已交付 chunk 回滚到 driver 就绪队列。
