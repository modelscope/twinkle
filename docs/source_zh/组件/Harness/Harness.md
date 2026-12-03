# Harness

Harness 让外部 CLI agent 程序（codex、ms-agent 等）驱动一个 episode：程序在 episode 的 `Env` session 内启动，它的每次模型请求由训练策略回答，rollout 把这些请求与回复记成可训练的轨迹。`MultiTurnRollout(harness=...)` 走这条路径。

## CliAgent 基类

`CliAgent` 只描述“怎样在一个任务上运行一个 agent 程序”，不涉及训练：

```python
from twinkle_agentic.harness import CliAgent

class CliAgent(ABC):
    protocol: Literal['chat', 'responses'] = 'chat'   # 程序说的 OpenAI 协议
    timeout: float = 1800.0                           # 程序被终止前的秒数

    def task(self, trajectory) -> str: ...            # 交给 agent 的任务文本
    def echo_fold(self, text: str) -> str: ...         # 续轮时 agent 回显的历史如何拼接
    def noise_reply(self, messages, tools, params) -> Optional[Dict]: ...
    @abstractmethod
    def command(self, *, task: str, base_url: str, api_key: str, workspace: str) -> str: ...
```

- `protocol`：`'chat'` 对应 `/v1/chat/completions`，`'responses'` 对应 `/v1/responses`。rollout 据此在本副本挂对应的 `PolicyEndpoint`。
- `timeout`：episode 没有别的上限，agent 自己决定何时结束；程序必须在完成后退出，退出即 episode 结束。
- `task(trajectory)`：交给 agent 的任务文本，默认 `default_task_text` 把轨迹里全部 system 与 user 消息按顺序拼成一个字符串。agent 程序自带 system prompt，只传最后一条 user 消息会丢掉调用方写的框架。
- `echo_fold(text)`：chat 协议的 agent 把一次长度续轮的片段拼成一条 assistant 消息发回来。默认按协议原样拼接；在发送前改写每条存储消息的 agent（ms-agent 去掉首尾空白）要覆盖成同样的改写，rollout 才能把片段折叠成 agent 眼中的同一字符串，把续轮识别为续轮，而不是当成一段被重写的历史。
- `noise_reply(messages, tools, params)`：程序发出但不该作为生成训练的请求（心跳、握手、期待特定形状的探测），子类在此返回完整的回复 dict（`message` / `finish_reason` / `usage`），原样回给程序；返回 `None` 则按生成处理。这类回复被 mask 掉，只保留对话前缀，不消耗采样。
- `command(task, base_url, api_key, workspace)`：返回一条 shell 命令，rollout 用 `env.run_script(episode_id, command, 'shell', timeout)` 在 episode 的 env session 内执行。
  - `base_url`：服务训练策略的 OpenAI 兼容端点，必须是 agent 实际调用的地址，否则训练的是另一个模型。
  - `api_key`：既是 API key，也是这个 episode 的身份；agent 无论怎么处理对话都必须持续发送这个 key，否则请求落不到任何 episode。
  - `workspace`：工作目录，env 不维护工作区时为 `''`。

## 内置 agent

### CodexAgent

运行 `codex exec`，走 Responses 协议。策略被声明为自定义 model provider（`model_providers.twinkle`），`base_url` 指向训练端点，key 从 `TWINKLE_API_KEY` 读取，镜像里的用户配置或 `OPENAI_*` 环境变量不能把 episode 指向别的模型。沙箱与审批关闭：env session 就是沙箱。

```python
from twinkle_agentic.harness import CodexAgent

harness = CodexAgent(
    model='twinkle-policy',     # 每次请求发送的模型名，端点忽略它
    install='npm i -g @openai/codex',   # agent 之前执行的 shell 命令，用 && 连接；镜像已带则不传
    extra_args='',              # 原样追加到 codex exec 末尾、任务之前
    timeout=1800,
)
```

### MsAgent

运行 `ms-agent run`，走 chat 协议。端点与 key 通过 `OPENAI_BASE_URL` / `OPENAI_API_KEY` 注入；ms-agent 用同名环境变量覆盖 config 叶子节点，因此 config 必须声明 `llm.openai_base_url` 与 `llm.openai_api_key` 两个叶子（值可以为空），注入才能生效并覆盖 yaml 里的硬编码；没有这两个叶子的 config 会退回 ms-agent 的默认服务端点（api.openai.com），环境变量本身不会创建键。`MsAgent` 在 episode 环境内校验实际加载的 config：`llm.service` 不是 openai、端点或 key 未绑定到本 episode、或既没有 `llm` 节点又不是 workflow config，都抛 `ValueError`。它在发送前对每条存储消息做 `strip()`，`echo_fold` 已覆盖为同样的规则。

```python
from twinkle_agentic.harness import MsAgent

harness = MsAgent(
    config=None,                # --config：config 目录或 repo id，在这里设 service: openai 与模型名
    output_dir='ms_agent_runs',  # 每个 episode 一个以 key 命名的子目录，相对路径相对 workspace
    install=None,
    trust_remote_code=False,     # 加载自定义 callback 或 tool 的 config 需要
    extra_args='',
    timeout=1800,
)
```

## 在 Rollout 中使用

```python
from twinkle_agentic.rollout import MultiTurnRollout

rollout = MultiTurnRollout(
    sampler,
    template=template,
    env=env,             # harness 需要在 env session 内启动 agent
    harness=harness,      # 与 tool_manager / followup_fn 互斥：agent 程序拥有自己的工具与循环
    max_turns=50,         # 每个 agent 请求一次 step
)
```

第一次 `step` 在 episode 的 env session 内运行 `command`，之后每次 `step` 回答程序的一个请求；程序退出后的下一次 `step` 返回轨迹。程序发来的 prompt 以 token 为准：只扩展已记录内容时只编码新增部分；程序重写历史时开启新 segment，`segment_policy='collect'` 把每段作为独立训练行。

## 自定义 agent

继承 `CliAgent`，实现 `command`；agent 有固定格式的握手或探测流量时覆盖 `noise_reply`，有自定义的消息改写时覆盖 `echo_fold`：

```python
from twinkle_agentic.harness import CliAgent

class MyAgent(CliAgent):
    protocol = 'chat'

    def command(self, *, task, base_url, api_key, workspace):
        return (f'cd {workspace} && OPENAI_BASE_URL={base_url} OPENAI_API_KEY={api_key} '
                f'my-agent run --task {task!r}')
```

`PolicyEndpoint` 是 rollout 前面的一个 OpenAI 协议服务，每个 rollout 副本一个，首次使用时启动；`ChatEndpoint` 与 `ResponsesEndpoint` 分别实现两种协议，按 `protocol` 选择。agent 的请求以其 API key 归属到 episode 的队列，不按对话内容匹配：同一任务的两个 episode 开头消息相同，按前缀匹配会把一个 episode 的 token 交给另一个。
