
# Challenger

Challenger 自动生成带校验脚本的任务：先让策略在沙箱里做出一个结果，再让它为该结果写检查脚本与任务描述，最后用若干次求解测量难度，产出两类可训练的组——出题侧与求解侧。

- `Challenger`：抽象基类，负责作业并发、批次形状与组准入。
- `AgenticChallenger`：内置实现，一个 episode 内完成“做、验、述”三步。

```python
from twinkle_agentic.challenger import AgenticChallenger

challenger = AgenticChallenger(sampler, env=env, num_solver_rollouts=8, pass_band=(1, 7))
for batch in challenger(batch_size=64, solver_ratio=0.5):   # ChallengeBatch
    for group in batch.challenger:   # 出题侧，每组 num_challenger_rollouts 条
        ...
    for group in batch.solver:       # 求解侧，每组 num_solver_rollouts 条
        ...
challenger.close()
```

## Challenger 基类

```python
Challenger(*, env, max_jobs=8, num_challenger_rollouts=8, num_solver_rollouts=8,
           pass_band=(1.0, 7.0), max_empty_rounds=0, group_admission_policy=None)
```

| 参数 | 含义 |
|---|---|
| `env` | 所有 episode 共用的 `Env`，出题、运行检查脚本与求解打分都在它的 session 内 |
| `max_jobs` | 同时运行的作业数；出题与求解在同一线程池里交错执行 |
| `num_challenger_rollouts` | 一个作业单元的出题次数，即出题侧一组的 size |
| `num_solver_rollouts` | 每个任务被求解的次数，即求解侧一组的 size；`0` 表示只出题 |
| `pass_band` | `(low, high)`：通过次数落在区间内的任务保留，需 `0 <= low <= high <= num_solver_rollouts` |
| `max_empty_rounds` | 连续多少个作业单元没有贡献任何可训练组后停止；`0` 不限制 |
| `group_admission_policy` | 可选的 `GroupAdmissionPolicy`，见 [GroupAdmissionPolicy](../优势/GroupAdmissionPolicy.md) |

子类实现 `_launch()`：提交下一个作业单元的全部作业（用 `_submit(job)`），数据耗尽时返回 `False`；返回 `True` 时至少提交一个作业。单元内最后一个完成的作业调用 `_complete(challenger_groups, solver_groups)` 交出结果。

### 迭代

`__call__(batch_size, total=None, solver_ratio=0.5)` 返回 `ChallengeBatch` 迭代器：

- `batch_size` 按轨迹数计，`solver_ratio` 是求解侧的份额；两者在运行开始时换算成整组数（`_quotas`），每批形状固定，实际轨迹数可能略大于 `batch_size`。
- `ChallengeBatch.challenger` / `.solver` 各是组的列表，`len(batch)` 是轨迹总数。
- 一个批次交付前会等所有在途作业结束：批次交付后调用方要执行优化器 step，跨 step 采样的组会在已不存在的权重下产生。超出配额的组直接丢弃，不留给下一批。
- `total` 限制累计交付的轨迹数，按整批取整。

### 组准入

`_complete` 对每个组依次检查：

1. 组内有成员没有奖励（`rewards` 为 `None` 或 NaN）→ 丢弃，原因 `unscored`；
2. 组内奖励全部相同（差异 ≤ 1e-9）或成员不足两条 → 丢弃，原因 `exact_dead`，这种组的优势全为零；
3. 传了 `group_admission_policy` 时再调用 `policy.evaluate(rewards, completions=...)`，`completions` 是各成员最后一条 assistant 文本，仅在配置了 `max_mean_pairwise_similarity` 时计算；拒绝原因取 `decision.primary_rejection_reason`。

单个作业抛异常只记一条 warning，不影响其他作业。`close()` 等待线程池结束；`env` 归调用方关闭。

## AgenticChallenger

```python
AgenticChallenger(
    backend,                       # 驱动出题与求解的 sampler
    *,
    env,                           # 与 Challenger 基类相同的参数照传
    api=None,                      # APISampler：接管追加的“写检查脚本 / 写题面”两步
    seed_fn=None,                  # 每个作业单元调用一次，返回值追加到开场指令
    check_retries=1,               # 检查脚本解析失败或运行失败后的重试次数
    problem_max_chars=8192,        # 题面超过该长度则拒绝
    check_language='python',       # 检查脚本语言，传给 env.run_script 的 interpreter
    parse_check_fn=None,           # 替代默认的 parse_fenced_code 从回复中提取脚本
    brittle_check_fn=None,         # 返回非空字符串则判定脚本脆弱并退回
    pass_rate_target=0.2,          # 出题奖励的目标通过率
    pass_rate_width=0.3,
    solver_rollout=None,           # 自定义求解 rollout；不传则内部构建
    followup_params=None,          # 追加轮次的采样参数
    checker=None,                  # checker(task) -> bool，额外过滤任务
    save_dir=None,                 # 落盘目录
    save_failed_rollouts=True,
    **rollout_kwargs,              # 其余传给 MultiTurnRollout
)
```

还有一组 prompt 覆盖参数：`system_prompt`、`from_scratch_prompt`、`from_seed_prompt`、`check_followup_prompt`、`check_retry_followup_prompt`、`check_parse_error_prompt`、`problem_followup_prompt`、`solver_system_prompt`。`rollout_kwargs` 不能包含 `env`、`followup_fn`、`on_episode_end`、`response_callback`、`harness`，它们由 `AgenticChallenger` 自己设置；`adapter_path`、`use_base_model` 会透传。

### 一次出题 episode

1. `_launch` 构造开场消息：`system_prompt` + （`seed_fn()` 非空时 `from_seed_prompt`，否则 `from_scratch_prompt`），为一个单元提交 `num_challenger_rollouts` 个 episode。
2. 每个 episode 在自己的 env session 内用工具完成任务；策略停止调用工具后，`followup_fn` 取 `env.snapshot(episode_id)`，为空则拒绝（`empty_workspace` / `snapshot_unavailable`），否则发出 `check_followup_prompt`，附上最终状态。
3. 策略回复一个围栏代码块作为检查脚本。解析失败发出 `check_parse_error_prompt` 重试；解析成功则在同一 session 内 `env.run_script(episode_id, script, interpreter=check_language)` 运行，退出码非零时把输出与新快照发回重试，最多 `check_retries` 次，仍失败拒绝（`check_run_fail`）。`brittle_check_fn` 命中（例如脚本比对文件大小或源码原文）时按失败处理，不运行。
4. 检查脚本通过后发出 `problem_followup_prompt`，策略只回复题面。去掉推理段与最外层围栏后即为任务（`parse_problem_statement`）；过长（`too_long`）、无法解析（`problem_parse_fail`）或 `checker(task)` 返回 `False`（`rejected_by_checker`）则拒绝。
5. `api` 不为 `None` 时第 3、4 步的追加轮次发给 `api`，acting 轮次仍走 `backend`；`api` 如何把追加轮写入训练数据由它的 `appended_as` 决定。

拒绝的 episode 没有任务，奖励 0，仍进入出题组——它的 0 分是组内其他成员的参照。

### 求解与奖励

每出一个任务就立刻提交 `num_solver_rollouts` 个求解作业，不等同单元其他出题结束。求解 prompt 是题面加 `solver_system_prompt`，`user_data` 带 `check_script` 与新的 `episode_id`。求解 episode 结束时 `on_episode_end=check_script_judge(check_language)` 在 session 关闭前运行检查脚本，退出码为 0 即通过，结果写在轨迹的 `episode_end['passed']`。传入自定义 `solver_rollout` 时必须用同一个 `on_episode_end` 构建，否则报错。

出题奖励只看通过率：

```python
gap = n_pass / num_solver_rollouts - pass_rate_target
reward = exp(-gap**2 / (2 * pass_rate_width**2))     # n_pass <= 0 时为 0
```

`num_solver_rollouts=0` 时任务直接记为 `kept`，奖励 0。`pass_band` 之外的任务记为 `outside_band`，其出题轨迹奖励仍按公式计算，但不交出求解组。

### 交出的组

一个单元交出一个出题组（全部出题轨迹，含被拒绝的）和至多一个求解组：通过率最接近目标的那个 `kept` 任务的 `num_solver_rollouts` 条求解轨迹，通过的奖励 1、未通过 0。同单元的任务共享 seed 与 prompt，训练多个只得到相关数据。

### 落盘

`save_dir` 非空时，每个出题轨迹写 `save_dir/trajs/<uuid>.npz`（`input_ids`、`labels`、`completion_mask`、`attention_mask`、`position_ids`、`logprobs`）并在 `save_dir/trajs/index.jsonl` 追加一行元数据：`side`、`group_id`、`proposal_index`、`outcome`、`reason`、`detail`、`reward`、`n_pass`、`n_rollouts`、`pass_rate`、`statement`、`check_script`、`seed`、`n_tokens`、`n_policy_tokens`、`has_logprobs`。`save_failed_rollouts=False` 时不写被拒绝的出题。`logprobs` 的个数必须等于 `labels != -100` 且 `completion_mask` 为真的 token 数，否则报错。

`close()` 先等待作业结束，再关闭内部构建的出题与求解 rollout；传入的 `solver_rollout` 归调用方关闭。

## 自定义 Challenger

继承 `Challenger` 实现 `_launch`，在作业中调用 `_submit`，单元完成时调用 `_complete`：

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

`_complete` 在工作线程中调用，不能阻塞。每条轨迹的 `rewards` 字段是准入读取的唯一信号；成员没有奖励时留 `None`，不要填 0。
