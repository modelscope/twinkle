# CompletionRewardMetric

`CompletionRewardMetric` summarizes rollout statistics in the RL training loop: reward mean and standard deviation, completion length, and time spent on generation and weight sync. It is not attached to the model; the recipe constructs and calls it in the loop itself:

```python
from twinkle.metric import CompletionRewardMetric

metrics = CompletionRewardMetric()
while ...:                                     # once per optimizer step
    metrics.reset()
    ...
    metrics.accumulate(
        None, None,
        rewards={'acc': rewards},               # {name: list of rewards for this step}
        completion_lengths=completion_lengths,  # token count of each completion
        generate_time=gen_time,                 # sampling time of this step (seconds)
        weight_sync_time=sync_time,             # weight sync time of this step (seconds)
    )
    logger.info(metrics.calculate())
```

`inputs` / `outputs` are not used, and `device_mesh` / `process_group` can be omitted: it only tallies the lists passed in by the driver and does not aggregate across ranks, so the rewards of each rank must first be gathered onto the driver by the caller.

## accumulate keywords

| Key | Meaning |
|---|---|
| `rewards` | `Dict[str, List[float]]`; lists under the same key are concatenated step by step |
| `completion_lengths` | `List[int]`, concatenated step by step |
| `generate_time` / `weight_sync_time` | one sample is appended per call; `None` appends nothing |

## Output

| Key | Meaning |
|---|---|
| `train/<name>_reward` / `train/<name>_reward_std` | mean and sample standard deviation of each reward name (0 with fewer than two samples) |
| `train/completion_length` | mean completion length |
| `profiling/Time taken: generate` | mean generation time |
| `profiling/Time taken: move_model_to_sampler` | mean weight sync time |

Items with nothing accumulated are not output; `calculate` does not `reset`, and `reset` is called by the recipe at the start of each step.
