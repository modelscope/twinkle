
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
