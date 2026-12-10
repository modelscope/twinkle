
# ClusterAdapter

`ClusterAdapter` adjusts replicas per role according to load during an async RL run, and lends the trainer's GPUs to the sampling side while the trainer waits for samples. `StreamingDriver` makes three calls: `adjust()` after every policy version change, `lend()` while waiting for a batch of data, and `reclaim()` before delivery.

In ms-swift it is enabled with `--resource_mode adaptive`; `estimate` and `manual` do not create an adapter. `--mode remote` and RFT do not support `adaptive`.

## Construction

```python
from twinkle_agentic.async_rl import ClusterAdapter

adapter = ClusterAdapter(
    {'sampler': sampler},                 # role -> pool handle; must provide pressure() / add_workers() / remove_workers()
    model=model,                          # the trainer model being lent; offloaded on lend, reloaded on reclaim
    lend_ranks=[0, 1, 2, 3],              # the trainer's GPUs; on lend the busiest role is scaled out onto these
    spare_ranks=[8, 9],                   # idle GPUs; adjust takes from here first
    warmups={'sampler': checkpoint_manager.warm},
    before_lend={'sampler': checkpoint_manager.prepare_for_lending},
    after_reclaim={'sampler': checkpoint_manager.restore_after_lending},
    widths={'sampler': 2},                # number of GPUs one replica of this role occupies
    window=3, ratio_up=1.5, ratio_down=1.2, cooldown=5,
    lend_idle_ratio=0.3,
    engine_memory_fraction=0.8,
)
```

| Parameter | Meaning |
|---|---|
| `roles` | Mapping from role name to pool handle. The handle must provide `pressure()`, `add_workers(...)`, and `remove_workers(...)` |
| `model` | Trainer model; required when `lend_ranks` is passed |
| `lend_ranks` / `spare_ranks` | The two groups of GPUs must not overlap |
| `warmups[role]` | Called on a new replica before it takes requests, usually to load the current weights |
| `before_lend` / `after_reclaim` | Come in pairs with the same key set; they prepare the offload and the restore respectively |
| `widths[role]` | Default 1 |
| `window` | Averaging window for pressure readings (by number of calls) |
| `ratio_up` / `ratio_down` | Migrate when the ratio of the average pressure of the busiest role to that of the idlest exceeds `ratio_up`, and stop once it drops below `ratio_down`; requires `1 <= ratio_down <= ratio_up` |
| `cooldown` | Minimum number of `adjust` calls between two migrations |
| `lend_idle_ratio` | Lend only when the waiting-time share of the previous step exceeds this |
| `engine_memory_fraction` | Fraction of GPU memory reserved by a scaled-out engine, used to check the remaining capacity before lending; `None` relies on OOM protection only |

ms-swift equivalents: `resource_flex_gpus` → `spare_ranks`, `resource_window_steps` → `window`, `resource_min_hold_steps` → `cooldown`, `vllm_gpu_memory_utilization` / `sglang_mem_fraction_static` → `engine_memory_fraction`. When the trainer is shared with other models, pass `lend=False` and `lend_ranks=None`.

## The three calls

### adjust

Called after every weight sync: it reads `pressure()` of all roles and averages over the last `window` calls. When the busiest role's average exceeds `ratio_up` times the idlest role's, it migrates the GPUs of one replica: if `spare_ranks` has idle GPUs it takes them from there, otherwise it retires the least-loaded replica of the idlest role. At most one migration per call, with at least `cooldown` calls between two migrations, until the ratio drops below `ratio_down`. A new replica goes through `warmups[role]` before taking requests.

### lend / reclaim

While the trainer waits for the next batch: lending happens only when the waiting share exceeds `lend_idle_ratio` and this wait is longer than the measured cost of the last few lend/reclaim cycles (10 s until measured). `model` is offloaded and the busiest role is scaled out onto `lend_ranks`. When `engine_memory_fraction` is passed, it first asks how much is left on each GPU after the offload; if the reservation does not fit, it skips lending and logs, rather than scaling out an engine that would OOM.

`reclaim()` before a batch is delivered: it retires the replicas on `lend_ranks` (in-flight requests are resubmitted to other replicas) and reloads `model`. When scaling out or warming up fails, `after_reclaim` restores in the same way.

Current limitation: `adjust` migrations do not weigh their own cost. Retiring a replica interrupts its in-flight requests (they are resubmitted and executed at least once), and the role being scaled out pays one weight sync; the decision looks only at the pressure ratio and a fixed `cooldown`.

## Resource planning

`RLResourceEstimator` estimates an `RLResourcePlan` from the model architecture, the prompt lengths and the memory budget before Ray is initialized. It takes plain values only and never reads a config object of any upper-layer framework; reading the configuration and writing the plan back are the caller's job.

```python
from twinkle_agentic.async_rl import resource_device_groups
from twinkle_agentic.async_rl.cluster_adapter import RLResourceEstimator

estimator = RLResourceEstimator(gpu_memory_gib=80, utilization=0.9)
plan = estimator.estimate(
    hf_config=hf_config, trainer_gpus=4, auxiliary_widths={'reward': 1},
    sampler_width=1, prompt_lengths=[512, 1024], max_completion_length=2048,
    trainer_parallel_spec='dp4', resource_total_gpus=8)
groups = resource_device_groups(plan)     # [('model', [...]), ('sampler', [...]), ('resource_flex', [...])]
```

- The constructor takes the per-card memory `gpu_memory_gib` and the usable fraction `utilization` (the share the sampling engine reserves).
- `estimate()` picks the smallest model-parallel width at which the trainer and the sampler each fit, with the sampler replica count defaulting to 1 (when `resource_total_gpus` is set, the remaining GPUs automatically add replicas). `max_num_seqs` is the number of tokens the KV cache can hold divided by the prompt p95 plus `max_completion_length`, then capped by `sampler_max_num_seqs`. `flex_ranks` is fixed to `resource_flex_gpus` GPUs, and in `adaptive` mode it must fit one complete sampler replica. An error is raised when the maximum prompt length plus `max_completion_length` exceeds `sampler_context`.
- `resource_overrides` can override `trainer_model_parallel_width`, `sampler_model_parallel_width`, `sampler_replicas`, `flex_gpus`, and `max_num_seqs`; the overridden values must still pass the memory check, and an error is raised if they contradict an explicit `trainer_parallel_spec`.
- The caller writes the plan back into its own configuration (the trainer's parallel layout, and the vLLM or SGLang parallel sizes).
- The per-role `ranks` of an `RLResourcePlan` must not overlap, and together with `flex_ranks` they must form a contiguous range starting from 0; `describe()` returns a readable description of the plan.
