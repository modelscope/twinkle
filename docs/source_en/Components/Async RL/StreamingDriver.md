
# StreamingDriver

`StreamingDriver` overlaps sampling with training: a background thread keeps submitting prompt rows to `MultiTurnRollout`, stepping them forward, and scoring finished episodes; once a whole group is ready, groups are assembled into a batch of `batch_size` rows and handed to the training loop. While a batch is being trained, the other episodes keep running in flight.

```python
from twinkle_agentic.async_rl import StreamingDriver

driver = StreamingDriver(
    dataloader, rollout,
    batch_size=64, num_generations=8,
    max_staleness=1, sync_interval=1, checkpoint_manager=ckpt_manager,
    orms=[acc_reward], orm_names=['acc'],
)
for rows, facts in driver:
    ...                                  # train one batch; rows are trajectories, facts is lightweight info aligned with rows
    ckpt_manager.sync_weights()          # new policy version
driver.close()
```

## Constructor arguments

| Parameter | Meaning |
|---|---|
| `dataloader` | Iterable producing batches of prompt rows; read `num_epochs` times |
| `rollout` | `MultiTurnRollout`; the driver calls its `step` to advance episodes |
| `batch_size` | Rows per batch; must be an integer multiple of `num_generations` |
| `num_generations` | Number of episodes per prompt row (one group) |
| `num_epochs` | Number of passes; a fractional value still reads one full pass |
| `max_steps` | Stop after this many batches are delivered; `None` means until the data is exhausted |
| `max_staleness` | The maximum number of versions a delivered group may lag behind the current policy |
| `sync_interval` | Number of batches trained between two weight syncs |
| `checkpoint_manager` | Its `version()` is the policy version; when not passed, the version is computed as delivered batches divided by `sync_interval`, used only for admission control, with nothing dropped |
| `orms` / `orm_names` | Outcome scorers `scorer([traj]) -> [score]`, called once per finished episode; `orm_names` are the key names in `facts['scores'][i]['rewards']['orm']`, and when not passed they are named by position `orm_0`, `orm_1` |
| `prms` / `prm_names` | Process scorers, called on the current trajectory at each closed segment; results are in `facts['scores'][i]['prm_segments']` |
| `prm_segment` | `prm_segment(sample, traj) -> bool`, whether the step that just ended closes a PRM segment; by default every step closes one, and the last step always closes one |
| `on_step` | `on_step(sample, prm_scores) -> bool`, called after the segment scores are available; returning `False` stops that episode (dropped as a failure); requires `prms` |
| `on_sample` | `on_sample(sample) -> Optional[bool]`, called for each scored episode; returning `False` drops it |
| `on_group` | `on_group(row, samples, attempt) -> list[traj]`, called once per complete group, see below |
| `max_group_regenerations` | Number of times a group may be replaced (by `on_group` or to fill missing members); once exhausted, the group is accepted as is, and dropped if incomplete |
| `cluster_adapter` | `ClusterAdapter`, see [ClusterAdapter](ClusterAdapter.md) |
| `max_no_slot_wait` | Wall-clock limit (in seconds) for a member to retry because the env pool is full; default 1800; beyond it the whole group is dropped |
| `streaming` | Whether to split one target optimizer step into complete-group chunks; default `False`, see "Chunked streaming GRPO" below |

## Iteration

A driver can be iterated only once, yielding `(rows, facts)` each time:

- `rows`: trajectories, passed through as is (references under Ray); the driver does not open them. With `segment_policy='collect'` one episode can be several rows.
- `facts`: lightweight fields aligned by row: `num_rows`, `episode_ids`, `prompt_lengths`, `response_lengths`, `response_length_min` / `_max` / `_sum`, `policy_versions`, `truncated`, `num_truncated`, `turns`, `version_spans`, `scores`. `rewards.orm` of `scores[i]` is `{orm name: float or None}`; with a baseline there is also `rewards.baseline`, and with PRM there is also `prm_segments = {'end_turns': [...], 'scores': {prm name: [...]}}`. A judge that gave no result is recorded as `None`, not 0. The `rewards.env` / `rewards.check` that the rollout writes onto the trajectory do not go into `facts`.

Each pull acknowledges that the previous batch has been taken by the training loop; while a batch is being trained, the other episodes keep running in flight. With a `checkpoint_manager`, episodes lagging more than `max_staleness` versions behind are evicted before delivery, and only those slots are refilled.

### Group lifecycle

1. Admission: as long as `_live` (admitted members not yet evicted) does not exceed `(max_staleness + 1) * sync_interval * batch_size`, take the next row from the dataloader and submit `num_generations` episodes for it.
2. Advance: the background thread calls `rollout.step` for each episode; after an episode ends, `orms` is called to score it, and it is dropped if `on_sample` returns `False`.
3. Settle: when the group has no unfinished members: if members were lost and `attempt < max_group_regenerations`, only the lost slots are redone (counted in `regenerated`); otherwise `on_group` decides whether to replace the group; finally the group enters the ready queue (`_accept`).
4. Delivery: handed to the training loop once `batch_size` rows have been gathered.

`on_group` returning an empty list accepts the group. When it returns non-baseline trajectories (exactly `num_generations` of them, with `user_data.sampling_params` overriding sampling) and `attempt < max_group_regenerations`, the whole group is replaced and resampled, and the replaced group goes through `on_group` again. When it returns trajectories with `user_data.role='baseline'`, the baseline is run first, and after scoring it is written into each member's `RolloutStatus.baseline`, then the group is accepted. When only baselines are returned, no further replacement is allowed.

### Env pool full

When `rollout.step` reports no free session, the member retries with exponential backoff plus jitter starting at 0.5 s and capped at 15 s, without consuming `max_group_regenerations`; beyond `max_no_slot_wait` the whole group is dropped (`no_slot_dropped`).

### Stop conditions

- `max_steps` batches delivered, or the data is exhausted with no episodes in flight: iteration ends.
- 32 consecutive episodes fail, or more than half of the last 256 episodes failed: the background thread raises, and the error is raised on the next pull.
- `close(timeout=30)`: stops in-flight episodes, closes the rollout, and returns the final `stats()`; a timeout raises `TimeoutError`, and episodes that fail to close raise `BaseExceptionGroup`. Calling `close` again confirms convergence.

## Handover capacity and weight publishing

The driver is responsible for admission, version accounting, and handing over completed records; the optimizer batch size and the publish timing are decided by the training recipe, which requests a publish in its own loop (`checkpoint_manager.sync_weights()`). The driver does not transfer weights; it only reads `version()` to judge freshness.

In-flight capacity is decided by the admission bound: `(max_staleness + 1) * sync_interval * batch_size` rows. Each handover is exactly `batch_size` rows (an integer multiple of `num_generations`); complete and scored groups stay contiguous, and unfinished or unscored groups stay in the buffer. Capacity and handover size have no separate knobs: to reserve generation work for the next batch, adjust `max_staleness` / `sync_interval`; to change the rows per handover, adjust `batch_size`. Iteration ends when the data is exhausted, there are no episodes in flight, and no groups are awaiting settlement; leftover rows short of a batch are not delivered. Neither capacity nor handover size relaxes version checking, and lagging members are still evicted by `max_staleness` before delivery.

When there is an active partial rollout, publishing in place must pause generation first and resume after the weight sync completes: `CheckpointEngineManager.sync_weights()` calls `sampler.pause_generation()` before the transfer and `resume_generation()` in `finally`. `pause_generation` prefers the engine's own pause, which freezes in-flight requests in place; next it uses the engine's wait mode; when neither is supported, it gates off new `sample` calls and waits for in-flight requests to finish. The incremental sync path holds the same pair of operations through `begin_delta_sync` / `publish_delta_sampler`; a failed transfer goes through `fail_delta_sampler`, which marks the sampler unavailable and aborts in-flight requests, and the whole training/rollout job must be restarted to re-seed. Pause or transfer failures propagate upward; generation is never resumed unconditionally.

`abort_all_inflight()` only interrupts the current in-flight requests without pausing the sampler; new submissions are still accepted, so it cannot serve as a safe publish barrier on its own. Pause, resume, and abort are all declared as `@remote_function(dispatch='all', collect='none', lazy_collect=False)`, dispatched to every replica with no result collection, so they are not blocked by someone's generation result collection. `ClusterAdapter` only does replica rebalancing and device lending (`adjust` / `lend` / `reclaim`); the publish transaction remains the responsibility of the recipe and the checkpoint manager.

## stats

`stats()` returns run counters: `admitted`, `dropped_stale`, `dropped_sample`, `dropped_group`, `episode_errors`, `stopped`, `regenerated`, `no_slot`, `no_slot_dropped`, `resumed_queries`, plus `version`, `handed`, `inflight`, `live`, `ready_rows`, and `train_idle_ratio` (the share of the previous batch's waiting time caused by the sampling side).

## checkpoint

`state_dict(trained_rows)` / `load_state_dict(state)` save and restore the original queries, the dataloader cursor, and delivered-but-unacknowledged batches, see [Agentic RL training resume](DurableRolloutResume.md).

## Chunked streaming GRPO

Agentic rollouts have long and uneven completion times. In the default mode the trainer waits
until all `batch_size` rows are ready. `streaming=True` splits one target optimizer step into
multiple complete-group chunks. Use the high-level `StreamingGRPOTrainer`, which owns the chunk
transaction, global normalization, zero-advantage skipping, failure cleanup, and driver commit:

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

The existing recipes expose one boolean switch:

- `cookbook/client/async_rl/streaming_multi_turn_grpo.py`: `train(chunked_updates=True)`;
- `cookbook/client/async_rl/client_orchestrated_grpo.py`: `train(chunked_updates=True)`;
- `cookbook/rl/async_rl/durable_multi_turn_grpo.py`: the existing `--streaming` flag.

The default remains the original full-batch path. Before enabling chunking, the recipes call
`model.streaming_unsupported_reason()` and automatically fall back to the non-chunked path with
a warning when the model strategy, loss, or gradient configuration is unsupported. Client and
server versions should carry the same capability so the remote preflight and cancellation
endpoints are available. Custom loops may iterate `StreamingDriver(streaming=True)` directly,
but must compute advantages locally per complete group rather than using cross-chunk batch-level
normalization.

For every target step, the driver delivers complete-group chunks as they become ready. For
larger targets it waits for roughly a quarter of the target groups before releasing the first
chunk so the first delivery is not a single group followed by one large tail. Partial gradients
accumulate across chunks. On the final chunk, the model applies one global sequence- or
token-count normalization, calls `clip_grad_and_step()` once, and publishes weights once. If
every advantage in the target step is zero, partial gradients are discarded and the optimizer
step is skipped while the target groups are consumed. On failure, the trainer calls
`model.cancel_streaming_update()` and `driver.abort_streaming_step()` so uncommitted groups are
returned to the ready queue. After a successful optimizer step, it calls
`driver.commit_streaming_step()`; direct driver consumers auto-commit a completed target on
their next pull.

`StreamingGRPOTrainer` yields one `StreamingUpdate` per completed target step with
`optimizer_step`, merged target-step `facts`, per-chunk advantage summaries, and an `updated`
flag. Partial chunks are never exposed to the training loop.

Each chunk fact additionally contains `streaming`, `streaming_final`, `streaming_step`,
`streaming_chunk`, `streaming_chunk_rows`, `streaming_chunk_groups`,
`streaming_step_groups`, and `streaming_step_rows`.

Capability preflight and the model-side guard require a `TransformersModel` path with an
optimizer, a strategy that does not own the optimizer step, and
`gradient_accumulation_steps=1` (the streaming transaction already accumulates chunks). The
current loss support boundary is:

- Supported: standard `GRPOLoss`, non-advanced or sequence-mean `PPOLoss`, `CISPOLoss` /
  `DISLoss`, `OPSDLoss`, `DRGRPOLoss`, `BNPOLoss(token_mean_scope='global')`,
  `REALLoss(beta=0)`, `GeoMeanLoss(beta=0)`, and compatible GRPO variants using the base
  sequence-mean reduction;
- Unsupported: batch-global `ClipCovLoss` / `KLCovLoss`, fused Liger loss,
  `BNPOLoss(token_mean_scope='micro')`, `REALLoss(beta>0)` / `GeoMeanLoss(beta>0)`, GRPO with
  SDAR distillation, FIPO, `top_entropy_quantile < 1`, and advanced PPO token-mean settings
  whose effective token mask can change across chunks;
- A streaming transaction is bound to one `loss_key` and one `loss_weight` and cannot be mixed
  with a legacy deferred backward transaction.

Additional boundaries:

- Compute advantages locally per complete group. The default group-scaled `GRPOAdvantage` is
  compatible; batch-level normalization across a chunked target is not.
- Save checkpoints only after the optimizer step has succeeded and committed.
  `StreamingDriver.state_dict()` rejects an uncommitted streaming transaction. Do not publish
  weights mid-step; the driver detects a policy-version change during a streaming transaction.
- `cluster_adapter` lends devices automatically while waiting for a chunk and reclaims them
  before delivery.
- With fp16, the transaction verifies that `GradScaler` did not change its scale between
  chunks; bf16/fp32 need no such check.
- If the stream ends before a target step completes, the driver raises and
  `StreamingGRPOTrainer` cleans both the model gradients and the uncommitted driver chunks.
