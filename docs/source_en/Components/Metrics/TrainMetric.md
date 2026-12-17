# TrainMetric

`TrainMetric` reports training progress: learning rate, iteration count, elapsed time and speed. It does not read `inputs` / `outputs`, and `device_mesh` and `process_group` can be omitted (single-process statistics, no cross-rank aggregation). The model has it by default.

```python
from twinkle.metric import TrainMetric
metric = TrainMetric()
metric.accumulate(None, None, lr=0.0001, step=10, gradient_accumulation_steps=16)
...
_metric = metric.calculate()
```

## Keywords read by accumulate

| Key | Meaning |
|---|---|
| `lr` | current learning rate; a list when the optimizer has multiple parameter groups |
| `step` | microbatch-level step count; iteration count = `step // gradient_accumulation_steps` |
| `gradient_accumulation_steps` | number of gradient accumulation steps, default 1 |

All of these are passed through by the training loop (see [Building Metrics](Building-Metrics.md)); the recipe does not need to pass them itself.

## Output

| Key | Meaning |
|---|---|
| `learning rate` | learning rate when there is a single parameter group, in scientific notation with six significant digits |
| `learning rate(param group N)` | one key per group when there are multiple parameter groups |
| `iters` | iteration count |
| `total time elapse` | time elapsed since the metric was constructed; in seconds within one minute, then in minutes |
| `speed` | iteration speed between two `calculate` calls, `iters/s` |

`reset` records the current `step` and time as the start of the next window; when the window length is 0 the speed is recorded as 0.

## ThroughputMetric

`ThroughputMetric` measures the token throughput of rollout and updates in RL training. It is fed counts explicitly by the training loop and is not among the model's default metrics.

```python
metric = ThroughputMetric()
metric.accumulate(prompt_lengths=[10, 12], response_lengths=[20, 0],
                  timings={'step': 30.0, 'gen': 12.0}, num_devices=8)
results = metric.calculate(prompt_width=16, response_width=32)
```

- `accumulate`: `prompt_lengths` / `response_lengths` are the token counts of each sample (they must have equal length and be non-negative integers); `timings` is the seconds of each stage, and `step` must be greater than 0; `num_devices` is the number of physical devices, and a `reset` is required after it changes.
- `calculate(prompt_width=None, response_width=None)`: `prompt_width` / `response_width` are the actual padding widths (used to compute the clipping ratio). When not passed, the maximum observed length is used; a value smaller than the actual maximum length raises an error.

| Key | Meaning |
|---|---|
| `perf/total_num_tokens`, `perf/num_prompt_tokens`, `perf/num_response_tokens`, `perf/num_samples` | token counts and sample count accumulated within the window |
| `perf/num_gpus`, `perf/time_per_step` | device count and accumulated seconds of the `step` stage within the window |
| `perf/throughput` / `perf/throughput_total` | tokens/s per device / in total |
| `perf/response_tokens_per_second`, `perf/samples_per_second` | rates of generated tokens and of samples |
| `timing_s/<stage>` | accumulated seconds of each stage; `timing_per_token_ms/<stage>` is converted using the corresponding token count |
| `prompt_length/*`, `response_length/*` | `mean`, `min`, `max`, `clip_ratio` (proportion of samples whose length equals the padding width) |
| `response/aborted_ratio` | proportion of samples with zero response length; `response_length_non_aborted/*` counts only non-empty responses |
