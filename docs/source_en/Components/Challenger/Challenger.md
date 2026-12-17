
# Challenger

Challenger generates tasks with verification scripts automatically: the policy first produces an artifact in a sandbox, then writes a check script and a task description for it, and finally several solver rollouts measure the difficulty. The result is two kinds of trainable groups, one for the challenger side and one for the solver side.

- `Challenger`: the abstract base class, responsible for job concurrency, batch shape, and group admission.
- `AgenticChallenger`: the built-in implementation, which completes the three steps "do, verify, describe" within one episode.

```python
from twinkle_agentic.challenger import AgenticChallenger

challenger = AgenticChallenger(sampler, env=env, num_solver_rollouts=8, pass_band=(1, 7))
for batch in challenger(batch_size=64, solver_ratio=0.5):   # ChallengeBatch
    for group in batch.challenger:   # Challenger side, num_challenger_rollouts trajectories per group
        ...
    for group in batch.solver:       # Solver side, num_solver_rollouts trajectories per group
        ...
challenger.close()
```

## Challenger base class

```python
Challenger(*, env, max_jobs=8, num_challenger_rollouts=8, num_solver_rollouts=8,
           pass_band=(1.0, 7.0), max_empty_rounds=0, group_admission_policy=None)
```

| Parameter | Meaning |
|---|---|
| `env` | The `Env` shared by all episodes; challenging, running the check script, and solver scoring all happen inside its session |
| `max_jobs` | Number of jobs running at the same time; challenger and solver jobs interleave in the same thread pool |
| `num_challenger_rollouts` | Number of challenger rollouts in one work unit, i.e. the size of one challenger-side group |
| `num_solver_rollouts` | Number of times each task is solved, i.e. the size of one solver-side group; `0` means challenging only |
| `pass_band` | `(low, high)`: tasks whose pass count falls in the interval are kept; requires `0 <= low <= high <= num_solver_rollouts` |
| `max_empty_rounds` | Stop after this many consecutive work units contribute no trainable group; `0` means no limit |
| `group_admission_policy` | Optional `GroupAdmissionPolicy`, see [GroupAdmissionPolicy](../Advantage/GroupAdmissionPolicy.md) |

A subclass implements `_launch()`: it submits all jobs of the next work unit (via `_submit(job)`) and returns `False` when the data is exhausted; when it returns `True` it must have submitted at least one job. The last job to finish in a unit calls `_complete(challenger_groups, solver_groups)` to hand over the results.

### Iteration

`__call__(batch_size, total=None, solver_ratio=0.5)` returns a `ChallengeBatch` iterator:

- `batch_size` counts trajectories and `solver_ratio` is the solver-side share; both are converted into whole group counts (`_quotas`) when the run starts. The shape of every batch is fixed, so the actual number of trajectories can be slightly larger than `batch_size`.
- `ChallengeBatch.challenger` / `.solver` are each a list of groups, and `len(batch)` is the total number of trajectories.
- A batch is not delivered until all in-flight jobs have finished: after a batch is delivered the caller runs the optimizer step, and groups sampled across steps would be produced under weights that no longer exist. Groups beyond the quota are discarded, not carried over to the next batch.
- `total` caps the cumulative number of delivered trajectories, rounded to whole batches.

### Group admission

`_complete` checks each group in turn:

1. A member of the group has no reward (`rewards` is `None` or NaN) → dropped with reason `unscored`;
2. All rewards in the group are identical (difference ≤ 1e-9) or there are fewer than two members → dropped with reason `exact_dead`; such a group has all-zero advantages;
3. If `group_admission_policy` is passed, `policy.evaluate(rewards, completions=...)` is then called. `completions` is the last assistant text of each member and is computed only when `max_mean_pairwise_similarity` is configured; the rejection reason is taken from `decision.primary_rejection_reason`.

An exception raised by a single job only logs a warning and does not affect other jobs. `close()` waits for the thread pool to finish; `env` is closed by the caller.

## AgenticChallenger

```python
AgenticChallenger(
    backend,                       # sampler that drives challenging and solving
    *,
    env,                           # the same argument as the Challenger base class, passed through
    api=None,                      # APISampler: takes over the two appended "write check script / write statement" steps
    seed_fn=None,                  # called once per work unit; the return value is appended to the opening instruction
    check_retries=1,               # retries after the check script fails to parse or fails to run
    problem_max_chars=8192,        # a statement longer than this is rejected
    check_language='python',       # check script language, passed as the interpreter to env.run_script
    parse_check_fn=None,           # replaces the default parse_fenced_code for extracting the script from the reply
    brittle_check_fn=None,         # a non-empty return string marks the script as brittle and sends it back
    pass_rate_target=0.2,          # target pass rate for the challenger reward
    pass_rate_width=0.3,
    solver_rollout=None,           # custom solver rollout; built internally if not passed
    followup_params=None,          # sampling parameters for appended turns
    checker=None,                  # checker(task) -> bool, an extra task filter
    save_dir=None,                 # output directory
    save_failed_rollouts=True,
    **rollout_kwargs,              # the rest are passed to MultiTurnRollout
)
```

There is also a set of prompt override arguments: `system_prompt`, `from_scratch_prompt`, `from_seed_prompt`, `check_followup_prompt`, `check_retry_followup_prompt`, `check_parse_error_prompt`, `problem_followup_prompt`, `solver_system_prompt`. `rollout_kwargs` must not contain `env`, `followup_fn`, `on_episode_end`, `response_callback`, or `harness`, which `AgenticChallenger` sets itself; `adapter_path` and `use_base_model` are passed through.

### One challenger episode

1. `_launch` builds the opening message: `system_prompt` + (`from_seed_prompt` if `seed_fn()` is non-empty, otherwise `from_scratch_prompt`), and submits `num_challenger_rollouts` episodes for one unit.
2. Each episode completes the task with tools inside its own env session. Once the policy stops calling tools, `followup_fn` takes `env.snapshot(episode_id)`; if it is empty the episode is rejected (`empty_workspace` / `snapshot_unavailable`), otherwise `check_followup_prompt` is sent with the final state attached.
3. The policy replies with a fenced code block as the check script. If parsing fails, `check_parse_error_prompt` is sent to retry; if parsing succeeds, `env.run_script(episode_id, script, interpreter=check_language)` runs it in the same session. A non-zero exit code sends the output and the new snapshot back for a retry, up to `check_retries` times; if it still fails the episode is rejected (`check_run_fail`). When `brittle_check_fn` fires (for example, the script compares file sizes or source text), it is treated as a failure and the script is not run.
4. Once the check script passes, `problem_followup_prompt` is sent and the policy replies with the statement only. After removing the reasoning section and the outermost fence, this is the task (`parse_problem_statement`); it is rejected if too long (`too_long`), unparseable (`problem_parse_fail`), or `checker(task)` returns `False` (`rejected_by_checker`).
5. When `api` is not `None`, the appended turns of steps 3 and 4 go to `api` while acting turns still go through `backend`; how `api` writes the appended turns into the training data is decided by its `appended_as`.

A rejected episode has no task and gets reward 0, but still enters the challenger group: its score of 0 is the reference for the other members of the group.

### Solving and rewards

As soon as a task is produced, `num_solver_rollouts` solver jobs are submitted without waiting for the other challengers in the unit to finish. The solver prompt is the statement plus `solver_system_prompt`, and `user_data` carries the `check_script` and a new `episode_id`. When the solver episode ends, `on_episode_end=check_script_judge(check_language)` runs the check script before the session closes; exit code 0 means pass, and the result is written to the trajectory's `episode_end['passed']`. When a custom `solver_rollout` is passed, it must be built with the same `on_episode_end`, otherwise an error is raised.

The challenger reward depends only on the pass rate:

```python
gap = n_pass / num_solver_rollouts - pass_rate_target
reward = exp(-gap**2 / (2 * pass_rate_width**2))     # 0 when n_pass <= 0
```

With `num_solver_rollouts=0`, the task is recorded directly as `kept` with reward 0. Tasks outside `pass_band` are recorded as `outside_band`; their challenger trajectory still gets a reward by the formula above, but no solver group is handed over.

### Groups handed over

One unit hands over one challenger group (all challenger trajectories, including rejected ones) and at most one solver group: the `num_solver_rollouts` solver trajectories of the `kept` task whose pass rate is closest to the target, with reward 1 for passes and 0 for failures. Tasks in the same unit share the seed and the prompt, so training on several of them only yields correlated data.

### Saving to disk

When `save_dir` is non-empty, each challenger trajectory is written to `save_dir/trajs/<uuid>.npz` (`input_ids`, `labels`, `completion_mask`, `attention_mask`, `position_ids`, `logprobs`) and one line of metadata is appended to `save_dir/trajs/index.jsonl`: `side`, `group_id`, `proposal_index`, `outcome`, `reason`, `detail`, `reward`, `n_pass`, `n_rollouts`, `pass_rate`, `statement`, `check_script`, `seed`, `n_tokens`, `n_policy_tokens`, `has_logprobs`. With `save_failed_rollouts=False`, rejected challengers are not written. The number of `logprobs` must equal the number of tokens where `labels != -100` and `completion_mask` is true, otherwise an error is raised.

`close()` first waits for the jobs to finish, then closes the internally built challenger and solver rollouts; a passed-in `solver_rollout` is closed by the caller.

## Custom Challenger

Subclass `Challenger`, implement `_launch`, call `_submit` inside jobs, and call `_complete` when a unit finishes:

```python
from twinkle_agentic.challenger import Challenger

class MyChallenger(Challenger):
    def _launch(self):
        row = next(self.rows, None)
        if row is None:
            return False
        self._submit(lambda: self._run_unit(row))
        return True

    def _run_unit(self, row):
        challenger_groups, solver_groups = ...
        self._complete(challenger_groups, solver_groups)
```

`_complete` is called in a worker thread and must not block. The `rewards` field of each trajectory is the only signal admission reads; leave it as `None` when a member has no reward, do not fill in 0.
