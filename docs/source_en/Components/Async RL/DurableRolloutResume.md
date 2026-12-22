# Agentic RL training resume

In async Agentic RL, when the trainer takes away a complete group, the rollout side usually still has several queries in the middle of multi-turn tool calls. If the process exits before these queries finish, restoring only the model parameters and the dataloader cursor loses prompts that have already been consumed.

This design puts the [StreamingDriver](StreamingDriver.md) into the model checkpoint's `component_states` and saves only the original queries and the scheduling cursor. It does not reuse Env snapshots, nor does it save half a trajectory, tool results, or a turn journal.

## Design boundaries

- `StreamingDriver` and the checkpoint manager each maintain their own component state; the sampler and the Env do not maintain state for them.
- The model, adapter, optimizer, scheduler, RNG, and the component states above are written into the same checkpoint by `model.save()`.
- `sync_weights()` keeps its original interface; training scripts are not required to pass in a `checkpoint_ref` or understand the commit protocol.
- On resume, the model checkpoint is loaded first, then the checkpoint manager is restored and weights are synced, and finally the saved queries are run from scratch as new groups.
- The current implementation does not depend on the resume interfaces of `LocalEnv`, `MultiTurnRollout`, or `ledger`.
- The save location reuses the model's existing local directory, OSS, or S3 storage implementation.

## Save

Run after each optimizer step completes:

```python
component_states = {
    "streaming_driver": driver.state_dict(),
    "checkpoint_manager": ckpt_manager.state_dict(),
}
checkpoint = model.save(
    f"policy-step-{step}",
    output_dir=str(checkpoint_root),
    adapter_name=adapter_name,
    save_optimizer=True,
    component_states=component_states,
)
ckpt_manager.sync_weights(merge_and_sync=False)
```

A LoRA sync with `merge_and_sync=False` has two phases: the first syncs the base model, the second syncs the adapter. Both at the start of training and after a checkpoint resume, the two syncs must be called first to complete the warm-up before the driver submits queries; afterwards each optimizer step only needs to sync the adapter once. The example script wraps these two steps in `warm_policy_weights()`.

`StreamingDriver.state_dict()` contains the following information:

| Field | Meaning |
| --- | --- |
| `queries` | Original queries that are still running at checkpoint time, waiting to be consumed, or **delivered but not yet acknowledged by the trainer** (`consumed_batches < handed`) |
| `pending_rows` | Original rows that the DataLoader has already yielded as a full batch but the driver has not yet admitted |
| `handed` | The number of delivered batches the driver will hold after resume; with a mid-batch save that batch is redelivered, so it is not counted |
| `replay_skip_rows` | The number of rows of the delivered-but-unacknowledged batch that the trainer has already trained on; equal to `batch_size` means the batch tail |
| `unacked_keys` / `unacked_live` | The query keys of the delivered-but-unacknowledged batch and their share of `active_live`, used to remove them when resuming at the batch tail |
| `prompts_drawn` | Number of admitted prompts, not including `pending_rows` |
| `policy_version` | Policy version observed by the driver at snapshot time |
| `base_version` | Starting policy version of the admission window |
| `consumed_batches` | Number of batches acknowledged as taken by the trainer |
| `live` | Cumulative number of admitted members that have not been evicted, including successfully delivered history |
| `active_live` | Number of members currently occupied by persisted queries |
| `loader_state` | The dataloader's own state; when absent, `prompts_drawn + len(pending_rows)` is used to restore the plain iterable cursor |

The state snapshot above does not modify admission, staleness, or sampling scheduling state. **Delivered but unacknowledged batches are still written into the snapshot**: `consumed_batches` only catches up to `handed` on the next pull, so with "save at every optimizer step", the snapshots taken during the first several steps of a batch are necessarily mid-batch. If that batch's queries were dropped, after resume there would be neither data to replay nor remaining budget, and the run would **end silently with zero updates** (`handed >= ceil(max_steps / steps_per_batch)`), violating consistency guarantee ③ below.

Chunked streaming GRPO checkpoints are valid only after the target optimizer step succeeds and
commits. `StreamingGRPOTrainer` calls `driver.commit_streaming_step()` after
`clip_grad_and_step()`, and only then calls `driver.state_dict(...)` and `model.save(...)`.
`StreamingDriver.state_dict()` rejects an uncommitted streaming transaction so half of an
optimizer step is never treated as a resumable boundary.

On resume the driver itself decides how to handle this batch from `replay_skip_rows`; the caller does not take part:

- **mid-batch** (`replay_skip_rows < batch_size`): replay the batch's queries, with the first delivery giving only the untrained rows (the rows / facts columns are trimmed by the same offset), and the trainer's slice loop consumes as usual.
- **batch tail** (`replay_skip_rows >= batch_size`): the whole batch has been trained; the queries in `unacked_keys` are neither replayed nor counted into `active_live`, so no generation is wasted.

The trainer side passes the trained row count at save time through `driver.state_dict(trained_rows=...)` (ms-swift `RolloutGeometry.trained_rows(global_step)`); if not passed it is recorded as 0 and resume follows the old semantics (replay the whole batch). If writing the new checkpoint fails, resuming from the previous checkpoint still replays that batch.

**Batch budget on the resume side**: the driver's `max_steps` counts delivered batches, while the trainer's `--max_steps` counts optimizer steps. On resume the budget must be `handed in the snapshot + ceil((max_steps - global_step) / steps_per_batch)` (ms-swift `swift/dev/recipe/utils.py::resolve_driver_batch_budget`, shared by policy and distill). The `handed` of a mid-batch snapshot already excludes the batch that will be replayed, so no extra correction is needed.

### Multimodal state

`component_states` ends up in `trainer_state.json`, so the state encoding stays JSON and does not use pickle. The following values in `queries` and `pending_rows` round-trip transparently:

- `torch.Tensor`: dtype, shape, and C-order raw bytes are saved, and the tensor is restored on load;
- `numpy.ndarray`: dtype, shape, and raw bytes are saved;
- `PIL.Image.Image`: saved as PNG bytes;
- `bytes` / `bytearray`: base64-encoded;
- nested list, tuple, mapping, and path.

A larger binary payload is compressed only when zlib makes it smaller. `pixel_values`, `image_grid_thw`, `video_grid_thw`, and the `{"bytes": ..., "path": ...}` image rows common in HF datasets can all be saved directly. This design increases the size of `trainer_state.json`, but keeps the checkpoint self-contained without an extra sidecar protocol or a change to the `model.save()` interface.

`live` is a cumulative admission count, not a count of only the episodes still running; historical members that completed and were delivered successfully still affect subsequent admission windows. On resume it first returns to the historical baseline of `live - active_live`, then `load_state_dict()` resubmits the queries and adds the new active members back, which avoids losing history or double counting. `base_version` and `consumed_batches` are restored together, so the capacity window is measured the same way before and after the restart.

## Resume

Restore the model first, then the checkpoint manager with a weight sync, and finally the driver:

```python
progress = model.resume_from_checkpoint(checkpoint, adapter_name=adapter_name)
component_states = progress.get("component_states") or {}
driver_state = component_states.get("streaming_driver")
manager_state = component_states.get("checkpoint_manager")

if manager_state is not None:
    ckpt_manager.load_state_dict(manager_state)
warm_policy_weights(ckpt_manager)
driver.load_state_dict(driver_state)
```

A plain model checkpoint without `streaming_driver` can still be restored with the original flow; the driver component state is not required. `StreamingDriver.load_state_dict()` resubmits the saved original queries. A group that has already generated part of its trajectory also starts over from the first user message, so the resume logic is independent of the specific Env.

## Consistency notes

When a model checkpoint is written successfully, the queries can be restored at least once. If a checkpoint happens to fall between a non-idempotent tool call and the completion of the group, replaying from the original query may execute that tool again. External tools in production should use business idempotency keys, or avoid triggering a checkpoint while an unreplayable operation is still in progress.

This design does not guarantee half-trajectory-level exactly-once, nor does it promise to keep already generated tokens. What it guarantees is:

1. A weight update does not simply delete group queries that are executing a tool;
2. The model checkpoint and the control state of the driver and checkpoint manager go through the same atomic save entry point;
3. After resume, prompts that have been consumed but not yet trained are not skipped;
4. When component state save/load is not called, the original sampling, admission, and staleness semantics are unchanged.

## Example

See the complete GSM8K two-GPU / multi-GPU example:

```bash
MODEL_GPUS=4 SAMPLER_GPUS=4 MAX_STEPS=100 \
  bash cookbook/rl/async_rl/durable_multi_turn_grpo.sh
```

Running the same command again loads the latest checkpoint and resumes the queries that have not finished in the checkpoint.
