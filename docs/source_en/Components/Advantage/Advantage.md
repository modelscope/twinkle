# Advantage

Advantage turns a batch of trajectories and the outputs of each forward pass (reference, teacher, old policy, value) into training target columns: it writes the per-sample advantage onto copies of the trajectories, folds in terms such as KL, PRM, and teacher reweighting, and returns `(new_trajs, summary)`.

## Basic interface

```python
from twinkle.advantage import Advantage

class Advantage:

    def __call__(self, trajs: List[Trajectory], **kwargs) -> Tuple[List[Trajectory], Dict[str, Any]]:
        ...

    def __call__(self, trajs, *, scores=None, ref_out=None, teacher_out=None, old_out=None,
                 value_out=None, global_step=0): ...
```

- trajs: trajectories of the same batch, each carrying response-frame fields such as `response_token_ids`
- scores: the per-row score columns attached by the driver at delivery time (named mappings such as `rewards.orm` and `rewards.baseline`, possibly containing `prm_segments`), aligned with the rows of trajs
- ref_out / teacher_out / old_out / value_out: response-frame outputs of `forward_only`; they may be lazy handles resolved inside the worker. The GRPO family reads the first three, GAE reads `ref_out` and `value_out`
- Return value: copies of the trajectories with advantage written in, plus summary metrics

## Constructor arguments

All arguments of `Advantage.__init__` are keyword arguments. An argument that the current configuration does not read raises `ValueError` at construction time instead of being silently ignored:

| Group | Arguments |
|---|---|
| Grouping and normalization | `num_generations=1`, `scale_rewards=None` (`'group'` / `'batch'` / `'none'` / `'gdpo'`) |
| Reward composition | `reward_weights` (weights of multiple ORMs), `env_reward_weight=1.0` (the `rewards.env` and `rewards.check` recorded by rollout) |
| KL | `beta=0.0`, `kl_in_reward=False`, `kl_kind='k3'` (PPO uses `'k1'`), `kl_coef=0.0` |
| PRM | `use_prm=False`, `prm_orm_mix=0.0`, `prm_weights` |
| Teacher reweighting | `teacher_reweight=None` (`'rlsd'` / `'expand'`), `teacher_kl_coef`, `rlsd_lambda`, `rlsd_lambda_warmup_steps`, `rlsd_lambda_decay_steps`, `rlsd_reweight_clip_range`, `rlsd_negative_only`, `sdar_loss_coef` |
| Importance sampling | `rollout_importance_sampling_mode`, `log_rollout_offpolicy_metrics` |
| GPG | `f_norm=1.0` (normalization constant of the advantage) |
| GAE | `gamma=1.0`, `gae_lambda=0.95`, `gae_lambda_alpha` (length-adaptive, overrides the fixed lambda), `normalize=True` |
| Multi-turn | `segment_discount=1.0` |

`use_prm` and `teacher_reweight` are mutually exclusive: both are per-token sources, and only one can be chosen.

## Available estimators

`twinkle.advantage.ESTIMATORS` registers by name:

| Name | Baseline | Description |
|---|---|---|
| `grpo` | In-group mean | Default; subtract the in-group mean, then normalize by `scale_rewards` |
| `rloo` | Leave-one-out mean | The baseline of each sample is the mean of the other samples in the group |
| `reinforce_plus_plus` | In-group mean | Differs from GRPO in that normalization uses the std of the advantage itself rather than the std of the reward |
| `reinforce_plus_plus_baseline` | In-group mean | Subtract the group mean, then whiten globally (subtract the batch mean, divide by the batch std) |
| `remax` | External baseline | Subtract a separately passed baseline reward (usually the reward of greedy decoding), `reward_baselines` |
| `opo` | Length-weighted group mean | The baseline is `sum(len_i * score_i) / sum(len_i)` |
| `gpg` | In-group mean | `alpha = batch_size / count_nonzero(scores)`; the advantage is multiplied by alpha and divided by `f_norm`, which upsamples effective samples when many samples have zero reward |
| `grpo_passk` | Second-largest value in the group | Only the best sample in the group has a non-zero advantage, equal to `r_max - r_second_max` (optionally divided by the in-group std) |

GAE is not in the `ESTIMATORS` registry. It is provided separately by `GAEAdvantage` (token-level estimation, requires the value pass).

### Standalone entry point for scalar rewards

To compute advantages for a set of scalar rewards only, use `compute_advantages`; no trajectories are needed:

```python
from twinkle.advantage import compute_advantages

rewards = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # 2 prompts × 4 samples
advantages = compute_advantages(rewards, num_generations=4, advantage_estimator='grpo', scale_rewards='none')
# Group 1 subtracts mean 0.5: [-0.5, 0.5, -0.5, 0.5]; group 2 subtracts mean 0.25: [0.75, -0.25, -0.25, -0.25]
```

`compute_advantages(rewards, num_generations, *, reward_weights=None, advantage_estimator='grpo', scale_rewards='group', kl_in_reward=False, beta=0.0, kl_values=None, reward_baselines=None, response_lengths=None, f_norm=1.0)` returns `List[float]`; samples whose `rewards` is NaN are ignored within their group and do not drag the whole group down.

See [GRPOAdvantage](GRPOAdvantage.md), [RLOOAdvantage](RLOOAdvantage.md), and [GroupAdmissionPolicy](GroupAdmissionPolicy.md) for details.

## How to choose

- `grpo`: the regular choice with about 4 samples per prompt
- `rloo`: a more accurate baseline when there are more than 8 samples
- `gae`: PPO with a value model

> The advantage estimator runs inside the worker and is exposed through `@remote_class`; the recipe calls `advantage(rows, ref_out=..., scores=...)` to get copies of the trajectories with advantage written in.
