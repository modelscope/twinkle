# GroupAdmissionPolicy

When all rewards in a GRPO group are identical, the centered advantages are all zero. For dense or composite rewards, a non-zero difference may also fall below the effective resolution of the reward, and normalization amplifies such a tiny difference into a strong relative signal. `GroupAdmissionPolicy` decouples the quality check from the sampling infrastructure and admits or rejects only complete prompt groups. Within a hard budget, the caller can resample valid groups instead of retrying without bound.

This component is intentionally imported through its dedicated submodule rather than re-exported from the `twinkle.advantage` root namespace: it applies to group-relative methods such as GRPO and DAPO-style training, not to every advantage estimator.

## Decision signals

The policy checks two classes of optional conditions:

- The reward condition checks the population standard deviation of the rewards, the reward range, and the number of non-trivial centered advantages; `min_reward_range` is the effective reward resolution defined by the scenario.
- The optional near-duplicate condition checks whether the string representations are too similar. The default token n-gram Jaccard is only a zero-dependency literal baseline and does not judge semantic equivalence; scenarios that need it can inject a custom scorer.

All thresholds are disabled by default, so the default policy admits every valid group and does not change existing training behavior.

```python
from twinkle.advantage.group_admission import (
    GroupAdmissionConfig,
    GroupAdmissionPolicy,
)

policy = GroupAdmissionPolicy(
    GroupAdmissionConfig(
        min_reward_std=1e-6,
        min_reward_range=0.02,
        min_nontrivial_advantages=2,
        max_mean_pairwise_similarity=0.95,
    )
)

decision = policy.evaluate(
    rewards=[0.0, 1.0, 0.0, 1.0],
    completions=["答案 A", "答案 B", "答案 C", "答案 D"],
)
if decision.admitted:
    train_complete_group()
```

A rejected group exposes one mutually exclusive `primary_rejection_reason`:

- `exact_dead`: the reward gate rejected an all-identical group;
- `near_tie`: the rewards are not identical but do not reach the configured dispersion or effective resolution;
- `redundant`: the reward signal is valid, but the near-duplicate gate rejected the group.

A failed external precondition has the highest priority and is uniformly labeled `external`; the underlying reasons of each gate are still kept in `decision.reasons`.

## Budget-aware resampling

`SamplingBudgetController` uses the exponential moving average of the valid-group rate to estimate how many groups the next round needs to resample, and it also enforces hard caps on the number of extra groups, the number of resampling rounds, the number of generated samples, and the number of generated tokens.

```python
from twinkle.advantage.group_admission import (
    SamplingBudgetConfig,
    SamplingBudgetController,
    SamplingBudgetState,
)

controller = SamplingBudgetController(
    SamplingBudgetConfig(
        max_extra_groups=16,
        max_extra_groups_per_round=4,
        max_resample_rounds=2,
        max_total_samples=128,
    )
)
state = SamplingBudgetState()

# Each element of decisions corresponds to one complete GRPO group in this round.
controller.observe_round(
    state,
    decisions,
    num_generations=4,
    generated_tokens=round_output_tokens,
)
plan = controller.plan_resampling(
    state,
    target_groups=8,
    num_generations=4,
)
sample_more_complete_groups(plan.extra_groups)
```

Resampling must use the same rollout policy snapshot as the first batch of candidates. The controller only plans the resampling volume; the caller still has to check the policy version and staleness.

For an end-to-end flow from GSM8K rollout, whole-group admission, and bounded resampling through GRPO advantage to the optimizer update, see
[`cookbook/rl/grpo/group_admission.py`](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/grpo/group_admission.py)
. The example is based on the official `short_math_grpo.py` configuration, and the first round and the resampled groups share the same rollout policy snapshot:

```bash
sh cookbook/rl/grpo/group_admission.sh --max-steps 2
```

In real rollouts, exact-dead and near-tie cases appear at random; deterministic coverage of the related branches is still guaranteed by `tests/advantage/test_group_admission.py`.

You can use `group_admission_metrics(decisions)` to record the valid-group rate, the separate rejection counts of the reward and near-duplicate conditions, and the mutually exclusive `exact_dead`, `near_tie`, and `redundant` counts. Ratios are computed by the caller from the raw counts so that a unified denominator can be used in distributed merging.

## Challenger integration

`twinkle_agentic.challenger.Challenger` keeps supplying new units when the completed units have not produced a trainable group, and by default discards groups whose rewards are all identical. Pass the policy to `AgenticChallenger` to apply resolution-aware admission at the existing group-atomic boundary (see [Challenger](../Challenger/Challenger.md)):

```python
challenger = AgenticChallenger(
    backend,
    env=env,
    group_admission_policy=policy,
)
```

When no policy is passed, the existing all-identical-group filtering remains unchanged. With the optional near-duplicate gate enabled, Challenger uses the last assistant text of each trajectory as the representation. The existing continuous replenishment and the `max_empty_rounds` semantics are unchanged. Other sampling loops that need hard budgets on sample count or tokens can still use a standalone `SamplingBudgetController`; Challenger never implicitly relaxes a gate.

## Non-goals

No gate is implicitly relaxed when the budget runs out; the caller skips the task or exits with a failure according to its own batch semantics. This component also does not modify the computation of the GRPO loss or the normalized advantage.
