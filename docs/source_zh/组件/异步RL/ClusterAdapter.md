
# ClusterAdapter

`ClusterAdapter` 在一次异步 RL 运行中按各角色的负载调整副本，并在训练器等待采样时把训练器的 GPU 借给采样侧。`StreamingDriver` 做三个调用：每次策略版本变化后 `adjust()`，等待一批数据时 `lend()`，交付前 `reclaim()`。

在 ms-swift 中由 `--resource_mode adaptive` 启用，`estimate` 与 `manual` 不创建 adapter；`--mode remote` 与 RFT 不支持 `adaptive`。

## 构造

```python
from twinkle_agentic.async_rl import ClusterAdapter

adapter = ClusterAdapter(
    {'sampler': sampler},                 # 角色 -> 池句柄，须有 pressure() / add_workers() / remove_workers()
    model=model,                          # 被借出的训练器模型，lend 时 offload、reclaim 时 reload
    lend_ranks=[0, 1, 2, 3],              # 训练器的卡；lend 时最忙的角色扩到这些卡上
    spare_ranks=[8, 9],                   # 空闲卡；adjust 优先从这里取
    warmups={'sampler': checkpoint_manager.warm},
    before_lend={'sampler': checkpoint_manager.prepare_for_lending},
    after_reclaim={'sampler': checkpoint_manager.restore_after_lending},
    widths={'sampler': 2},                # 该角色一个副本占几张卡
    window=3, ratio_up=1.5, ratio_down=1.2, cooldown=5,
    lend_idle_ratio=0.3,
    engine_memory_fraction=0.8,
)
```

| 参数 | 含义 |
|---|---|
| `roles` | 角色名到池句柄的映射。句柄需提供 `pressure()`、`add_workers(...)`、`remove_workers(...)` |
| `model` | 训练器模型；传 `lend_ranks` 时必须传 |
| `lend_ranks` / `spare_ranks` | 两组卡不能重叠 |
| `warmups[role]` | 新副本在接请求前调用，通常是加载当前权重 |
| `before_lend` / `after_reclaim` | 成对出现、键集合相同，分别准备 offload 与恢复 |
| `widths[role]` | 默认 1 |
| `window` | 压力读数的平均窗口（按调用次数） |
| `ratio_up` / `ratio_down` | 最忙与最闲角色的平均压力之比超过 `ratio_up` 时迁移，降到 `ratio_down` 以下停止；须 `1 <= ratio_down <= ratio_up` |
| `cooldown` | 两次迁移之间至少间隔的 `adjust` 调用次数 |
| `lend_idle_ratio` | 上一步等待时间占比超过它才借出 |
| `engine_memory_fraction` | 扩容引擎预留的显存比例，用于借出前核对余量；`None` 只靠 OOM 保护 |

ms-swift 的对应关系：`resource_flex_gpus` → `spare_ranks`，`resource_window_steps` → `window`，`resource_min_hold_steps` → `cooldown`，`vllm_gpu_memory_utilization` / `sglang_mem_fraction_static` → `engine_memory_fraction`。训练器被其他模型共用时传 `lend=False`，`lend_ranks` 为 `None`。

## 三个调用

### adjust

每次权重同步后调用：读取全部角色的 `pressure()`，对最近 `window` 次取平均；最忙角色的平均值超过最闲角色 `ratio_up` 倍时迁移一个副本的卡——`spare_ranks` 有空闲卡时从那里取，否则退役最闲角色负载最低的副本；每次调用至多迁移一个，两次迁移间隔至少 `cooldown` 次调用，直到比例降到 `ratio_down` 以下。新副本先经 `warmups[role]` 再接请求。

### lend / reclaim

训练器等待下一批数据时：等待占比超过 `lend_idle_ratio`，且这次等待的时间超过最近几次借还周期的实测耗时（未测过前按 10 s）才借出。`model` 被 offload，最忙的角色扩到 `lend_ranks` 上。传了 `engine_memory_fraction` 时先询问 offload 后每张卡还剩多少，预留不下就跳过借出并记日志，而不是扩出一个会 OOM 的引擎。

交付一批前 `reclaim()`：退役 `lend_ranks` 上的副本（在途请求重新提交到其他副本）并 reload `model`。扩容或预热失败时同样经 `after_reclaim` 恢复。

当前限制：`adjust` 的迁移不衡量自身代价——退役副本会中断其在途请求（重新提交，至少执行一次），扩容角色要付一次权重同步；决策只看压力比与固定 `cooldown`。

## 资源规划

`estimate_plan(...)` 在 Ray 初始化前根据模型配置与 prompt 长度估算一份 `RLResourcePlan` 并写回配置，`resource_mode='manual'` 时返回 `None`。

```python
from twinkle_agentic.async_rl import estimate_plan, resource_device_groups

plan = estimate_plan(
    model_config=hf_config, distributed_config=dist_config, rollout_config=rollout_config,
    template=template, prompt_rows=rows, auxiliary_groups=[('reward', 1)],
    max_completion_length=2048)
groups = resource_device_groups(plan)     # [('model', [...]), ('sampler', [...]), ('resource_flex', [...])]
```

- `RLResourceEstimator.from_rollout_config(rollout_config)` 读 `resource_gpu_memory_gib`（未设时报错）与引擎显存比例；`estimate()` 选训练器与采样器各自能放下的最小模型并行宽度，采样器副本数默认 1（设了 `resource_total_gpus` 时用剩余卡自动补副本），`max_num_seqs` 为 KV 缓存可容纳的 token 数除以 prompt p95 加 `max_completion_length`，再与 `vllm_max_num_seqs` 取小。`flex_ranks` 固定为 `resource_flex_gpus` 张卡，`adaptive` 模式下须能放下一个完整的采样器副本。prompt 最大长度加 `max_completion_length` 超过引擎上下文时报错。
- `resource_overrides` 可覆盖 `trainer_model_parallel_width`、`sampler_model_parallel_width`、`sampler_replicas`、`flex_gpus`、`max_num_seqs`；覆盖后的值仍要满足显存检查，与显式 `parallel_spec` 矛盾时报错。
- `apply_plan` 把规划写回配置：`parallel_spec`（训练器已显式指定时不改）、vLLM 的 `vllm_tensor_parallel_size` / `vllm_data_parallel_size` / `vllm_max_num_seqs` 或 SGLang 的 `sglang_tp_size` / `sglang_dp_size`。
- `RLResourcePlan` 的各角色 `ranks` 不能重叠，与 `flex_ranks` 合起来须是从 0 开始的连续区间；`describe()` 返回可读的规划说明。
