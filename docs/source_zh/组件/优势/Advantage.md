# Advantage

Advantage 把一批轨迹与各前向通道（reference、teacher、old policy、value）的输出变成训练目标列：逐样本 advantage 写到轨迹副本上，并把 KL、PRM、教师重加权等项一并折入，返回 `(new_trajs, summary)`。

## 基本接口

```python
from twinkle.advantage import Advantage

class Advantage:

    def __call__(self, trajs: List[Trajectory], **kwargs) -> Tuple[List[Trajectory], Dict[str, Any]]:
        ...

    def __call__(self, trajs, *, scores=None, ref_out=None, teacher_out=None, old_out=None,
                 value_out=None, global_step=0): ...
```

- trajs: 同一批的轨迹，每条带 `response_token_ids` 等响应帧字段
- scores: driver 交付时附带的逐行分数列（`rewards.orm`、`rewards.baseline` 等命名映射，可含 `prm_segments`），与 trajs 行对齐
- ref_out / teacher_out / old_out / value_out: `forward_only` 的响应帧输出，可以是 lazy 句柄，在 worker 内解析；GRPO 族读前三者，GAE 与 [ARQ-PPO](ARQPPO.md) 读 `ref_out` 与 `value_out`
- 返回值：写好 advantage 的轨迹副本与汇总指标

## 构造参数

`Advantage.__init__` 全部为关键字参数，当前配置不读取的参数会在构造时报 `ValueError`，不会静默忽略：

| 组 | 参数 |
|---|---|
| 分组与归一化 | `num_generations=1`，`scale_rewards=None`（`'group'` / `'batch'` / `'none'` / `'gdpo'`） |
| 奖励合成 | `reward_weights`（多 ORM 的权重），`env_reward_weight=1.0`（rollout 记录的 `rewards.env` 与 `rewards.check`） |
| KL | `beta=0.0`，`kl_in_reward=False`，`kl_kind='k3'`（PPO 用 `'k1'`），`kl_coef=0.0` |
| PRM | `use_prm=False`，`prm_orm_mix=0.0`，`prm_weights` |
| 教师重加权 | `teacher_reweight=None`（`'rlsd'` / `'expand'`），`teacher_kl_coef`，`rlsd_lambda`、`rlsd_lambda_warmup_steps`、`rlsd_lambda_decay_steps`、`rlsd_reweight_clip_range`、`rlsd_negative_only`，`sdar_loss_coef` |
| 重要性采样 | `rollout_importance_sampling_mode`，`log_rollout_offpolicy_metrics` |
| GPG | `f_norm=1.0`（advantage 的归一化常数） |
| GAE | `gamma=1.0`，`gae_lambda=0.95`，`gae_lambda_alpha`（长度自适应，覆盖固定 lambda），`normalize=True` |
| 多轮 | `segment_discount=1.0` |

`use_prm` 与 `teacher_reweight` 互斥：两者都是逐 token 的来源，只能选一个。

## 可用的估计器

`twinkle.advantage.ESTIMATORS` 按名字注册：

| 名字 | 基线 | 说明 |
|---|---|---|
| `grpo` | 组内均值 | 默认；组内减均值后按 `scale_rewards` 归一化 |
| `rloo` | 留一均值 | 每个样本的基线是组内其他样本的均值 |
| `reinforce_plus_plus` | 组内均值 | 与 GRPO 的区别是按 advantage 自身的 std 归一化，而不是奖励的 std |
| `reinforce_plus_plus_baseline` | 组内均值 | 减组均值后再做全局白化（减 batch 均值，除 batch std） |
| `remax` | 外部基线 | 减去单独传入的基线奖励（通常是贪心解码的奖励），`reward_baselines` |
| `opo` | 长度加权组均值 | 基线为 `sum(len_i * score_i) / sum(len_i)` |
| `gpg` | 组内均值 | `alpha = batch_size / count_nonzero(scores)`，advantage 乘 alpha 后除以 `f_norm`，零奖励样本多时放大有效样本 |
| `grpo_passk` | 组内次大值 | 只有组内最优样本有非零 advantage，等于 `r_max - r_second_max`（可选再除以组内 std） |

GAE 不在 `ESTIMATORS` 注册表内，由 `GAEAdvantage` 单独提供（token 级估计，需要 value 通道）。ARQ-PPO 也不在组基线表中：它使用单轨迹的 turn 级奖励、V/Q 读数和 turn-level GAE，由
`ARQPPOAdvantage` 单独提供，详见 [ARQ-PPO](ARQPPO.md)。

### 标量奖励的独立入口

只需对一组标量奖励算 advantage 时，用 `compute_advantages`，不需要轨迹：

```python
from twinkle.advantage import compute_advantages

rewards = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # 2 个 prompt × 4 个样本
advantages = compute_advantages(rewards, num_generations=4, advantage_estimator='grpo', scale_rewards='none')
# 第一组减均值 0.5: [-0.5, 0.5, -0.5, 0.5]；第二组减均值 0.25: [0.75, -0.25, -0.25, -0.25]
```

`compute_advantages(rewards, num_generations, *, reward_weights=None, advantage_estimator='grpo', scale_rewards='group', kl_in_reward=False, beta=0.0, kl_values=None, reward_baselines=None, response_lengths=None, f_norm=1.0)` 返回 `List[float]`；`rewards` 为 NaN 的样本在组内被忽略，不拉低整组。

详见 [GRPOAdvantage](GRPOAdvantage.md)、[RLOOAdvantage](RLOOAdvantage.md) 与 [GroupAdmissionPolicy](GroupAdmissionPolicy.md)。

## 如何选择

- `grpo`：每个 prompt 4 个左右样本的常规选择
- `rloo`：样本数在 8 个以上时基线更准
- `gae`：有 value model 的 PPO
- `arq_ppo`：单轨迹、多轮工具任务，希望共享 LM head 同时输出策略、V 和 Q

> 优势估计器在 worker 内运行，通过 `@remote_class` 暴露；recipe 用 `advantage(rows, ref_out=..., scores=...)` 调用拿到写好 advantage 的轨迹副本。
