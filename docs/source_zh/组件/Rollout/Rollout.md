# 多轮 Rollout

`MultiTurnRollout` 是 Agentic 的多轮 rollout 引擎：每条轨迹（episode）在一个 `Env` session 内多轮生成、调用工具、读取观测，直到自然结束或触及上限，最后返回可训练的轨迹。每轮 assistant 可由本地 sampler、外部 API（经 `APISampler`）或 `response_callback` 逐轮选择的后端生成。

## 两种驱动方式

- **工具循环**（不传 `harness`）：每次 `step` 是一次生成，生成结果调用工具时再执行一轮工具。工具来自共享的 `tool_manager`（计算器、搜索 API 等不绑定 session 的工具），传入 `env` 时再加上绑定到 episode session 的环境工具。没有工具也没有 `followup_fn` 时退化为单轮采样。
- **agent 程序**（传 `harness`，需要 `env`）：第一步在 episode 的 env session 内启动外部 CLI agent（codex、ms_agent 等），把它指向本副本的 `PolicyEndpoint`；之后每次 `step` 回答它的一个请求。agent 发来的 prompt 以 token 为准：只扩展已记录内容时只编码新增部分，重写历史时开启新 segment（返回最后一个，`segments` 给出数量）。程序退出后的下一次 `step` 返回轨迹。

同一 episode 的 `step` 按 `episode_id`（取自参数或 `user_data`）路由到持有它的副本。中间 step 返回消息视图，最后一步返回轨迹及其 token 账目（`input_ids`、`labels`、`completion_mask`、`logprobs`、多模态特征）。

## 构造

```python
from twinkle_agentic.rollout import MultiTurnRollout
from twinkle.data_format.sampling import SamplingParams

rollout = MultiTurnRollout(
    sampler=sampler,
    template=template,
    sampling_params=SamplingParams(temperature=0.7, max_tokens=4096),
    env=env,
    tool_manager=tool_manager,
    max_turns=6,
    max_trajectory_tokens=8192,
)
```

| 参数 | 说明 |
|---|---|
| `sampler` | 回答每次生成。传了 `template` 时必须返回采样的 token id（`new_input_feature`），twinkle sampler 的 `sample` 须声明 `enable_continous_work`；`APISampler` 同样可用。不传 `template` 时 episode 按消息记账（纯文本后端），结果是 transcript 而不是可训练样本 |
| `template` | 编码开头与其后的每段桥接 token |
| `sampling_params` | 每次生成的默认参数，`user_data.sampling_params` 可按 episode 覆盖；有 `template` 时强制 `logprobs`（作为 old_logps） |
| `max_turns` | 工具循环的生成次数上限，每次批准的 follow-up 增加一次，默认 6 |
| `max_trajectory_tokens` | 超过即截断结束 episode 的总长度 |
| `env` | `Env` 组件，每个 episode 一个 session |
| `tool_manager` | 所有 episode 共享的工具，按 episode 复制 |
| `harness` | `CliAgent` 子类，episode 由该外部程序驱动。agent 程序拥有自己的工具与循环，不能与 `tool_manager` 或 `followup_fn` 同传 |
| `response_callback` | `(view, state_or_feature, params) -> SampledSequence`，替换 sampler 调用（例如把部分轮次路由到另一后端） |
| `followup_fn` | `(trajectory, n_followups) -> text 或 (text, SamplingParams) 或 None`。模型未调用工具时调用，返回文本则作为一条 user 消息追加并继续生成（follow-up 轮不再带工具 schema），可同时返回该轮的采样参数；返回 `None` 结束 episode。每个 episode 最多 20 次 follow-up，防止回调永不返回 `None` |
| `on_episode_end` | `(trajectory, env, episode_id) -> value`，在 env session 关闭前执行（读取工作区的检查）；返回 dict 并入 `RolloutStatus.extra` |
| `stop_after_stuck_turns` | 连续多少个卡住的工具轮次后结束 episode，0 不触发 |
| `max_malformed_retries` | 工具标记无法解析的回复被告知并重试的次数，默认 2 |
| `adapter_path` / `use_base_model` | 每次生成使用的权重 |
| `concurrency` | `__call__` 运行 episode 的线程数，`None` 为每条轨迹一个 |
| `segment_policy` | 上下文压缩边界的处理：`'drop'`（默认）只保留最后一段可训练，episode 一行；`'collect'` 每一段都作为独立训练行 |
| `seed` | 采样种子 |

`sampler` 与 `response_callback` 至少传一个。episode 超过 `episode_idle_timeout`（1800 秒）没有 step，其他 step 可释放其 session 与 agent，防止 driver 退出后永久占用。

## 调用方式

```python
# 整批跑到底，按输入顺序返回
results = rollout(trajectories)

# 逐步推进：第一次调用打开 episode，之后传入上一次返回的第一个 row
rows, status = rollout.step(traj, episode_id=None, session_wait=None)

# 丢弃 episode：结束 agent，关闭 env session
rollout.stop(traj, episode_id)

# 展示用流式输出：实时产生 token 增量，最后给出 transcript，不是可训练轨迹；只在进程内可用
for delta in rollout.stream(trajectory, sampling_params=None):
    ...
```

- `__call__(trajectories)`：所有轨迹跑到结束。抛 `EpisodeError` 的 episode 以输入原样返回，`stop_reason='generation_error'`，原因在 `error`。`segment_policy='collect'` 下发生压缩的 episode 每段一行，输出可能多于输入。
- `step(traj, episode_id=None, session_wait=None)`：推进一次生成，返回 `(rows, RolloutStatus)`，`status.done` 标记结束。`session_wait` 只转发给开场的 `env.reset`：driver 的准入循环传 `0`，session 池满时返回 `no_slot` 状态稍后重试而不阻塞；`__call__` 与 `stream` 保持 `None`，用 env 默认等待。
- `stop(traj, episode_id)`：丢弃 episode。
- `stream(trajectory, sampling_params=None)`：仅展示的流式变体，在消息层跑工具循环并实时产生 `StreamDelta` / `StreamToolCall`，以 `StreamDone` 结束。生成器不能跨 Ray 边界。

## RolloutStatus

```python
@dataclass
class RolloutStatus:
    prompt_id: str = ''
    episode_id: str = ''
    group_key: str | None = None
    role: str = ''
    policy_version: int = 0
    version_span: int = 0
    turns: int = 0
    done: bool = False
    stop_reason: str | None = None
    truncated: bool = False
    no_slot: bool = False
    token_lengths: tuple[int, int] | None = None
    routing_exported: bool = False
    env_reward: float = 0.0
    orm_reward: list[float] | None = None
    prm_rewards: list[list[float]] | None = None
    baseline: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
```

`policy_version` 与 `version_span` 记录该 episode 跨越的策略版本，供异步训练的陈旧度检查；`routing_exported` 标记 MoE 路由是否由 sampler 导出（R3 回放）。`env_reward` 是 env session 各 step 奖励之和；`orm_reward` / `prm_rewards` / `baseline` 由 driver 填入（每个 ORM 一个值，PRM 每段一个值，baseline 是组内基线 episode 的 ORM 行）；`on_episode_end` 返回的 dict 并入 `extra`。

## 输出字段

最后一步返回的轨迹字典包含：

| 字段 | 说明 |
|---|---|
| `messages` | 含工具轮次的完整对话 |
| `input_ids` / `labels` | 完整序列的 token 与训练标签，工具轮次与生成提示的 `labels = -100`，不重新解码再编码历史 |
| `completion_mask` | 由 policy 生成且有 rollout log probability 的位置 |
| `logprobs` | 每个 token 的对数概率 |
| `turns` | 执行的轮次数 |
| `stop_reason` | `'stop'`、`'length'`、`'max_turns'` 或 `'generation_error'` |
| `truncated` | 是否被截断而非自行结束：生成触及 `max_tokens`、达到轮次上限，或被长度上限丢弃 |

### 停止原因

| 原因 | 说明 |
|---|---|
| `stop` | 助手回复未包含工具调用（自然结束） |
| `length` | 生成达到 token 上限 |
| `max_turns` | 达到工具轮次上限且没有 follow-up |
| `generation_error` | 后端未能返回有效响应，或 episode 无法产生样本 |

## API 与混合后端

纯 API 模式用 `APISampler` 作为 `sampler`，仍需传 `template` 把外部回复编码成训练侧一致的 token：

```python
from twinkle_agentic.protocol.openai import OpenAI
from twinkle_agentic.protocol.api_sampler import APISampler
from twinkle_agentic.rollout import MultiTurnRollout

api = OpenAI(model='qwen3.5-32b', base_url='http://localhost:8000/v1', concurrency=8)
sampler = APISampler(api, template, appended_as='demonstration')
rollout = MultiTurnRollout(sampler, template=template, tool_manager=tool_manager, max_turns=6)
results = rollout(trajectories)
```

API 轮没有 rollout log probability：`appended_as='demonstration'` 让它参与 SFT 但跳过 GRPO，`'context'` 让它完全不参与训练。需要逐轮切换后端时传 `response_callback`。

## 远程部署

`MultiTurnRollout` 的 `step` / `stop` / `stream` 由 `@remote_function` 装饰并按 `episode_id` 粘性路由，作为 Ray 副本部署时调用方拿到的是同一接口；driver 侧按 episode 调 `step`，由持有该 episode 的副本执行。`ledger.observe` 在每轮工具调用后记录 token 跨度并置 `labels=-100`，历史部分不重新编码。
