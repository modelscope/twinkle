# 执行环境（Envs）

Envs 模块提供 Agentic RL 的执行环境：模型在多轮 rollout 中调用工具，环境执行工具并返回观测与奖励。内置四种环境：

| 类 | 运行位置 | 隔离 | 适用 |
|---|---|---|---|
| `LocalEnv` | 训练主机子进程 | 新 session + 地址空间上限，无文件系统与网络隔离 | 几条 assert 的纯计算检查 |
| `OpenEnv` | 训练进程内直接实例化 OpenEnv 的 Environment | 无 | 棋类、文本游戏等轻量环境 |
| `OpenEnvClient` | 独立 OpenEnv 服务的 WebSocket session | 进程或容器级 | 代码执行等需要隔离或独立扩缩的环境 |
| `AgentEnv` | AgentENV / E2B 的 microVM 沙箱 | 虚拟机级 | 需要写文件、装包、开子进程的任务 |

## Env 基类

一个 `Env` 组件同时服务多个 episode，每个 episode 是一个以 `episode_id` 为键的 session：

```python
from twinkle_agentic.envs.base import Env, StepResult

env = SomeEnv(max_sessions=64, remote_group='env')
result = env.reset(episode_id)                    # 打开 session，返回首个观测；满员时等待
result = env.step(episode_id, tool_name, arguments)
code, out = env.run_script(episode_id, source)    # verifier 的脚本，在同一 session 内执行
reward = env.close(episode_id)                    # 返回该 episode 的累计奖励，释放 session
```

| 方法 | 说明 |
|---|---|
| `reset(episode_id, traj=None, wait=None)` | 打开 episode 的 session；同一 id 已有 session 时先关闭。`wait` 覆盖本次调用的等待策略：正数最多等这么多秒后抛 `TimeoutError`，`None` 一直等，`0` 立即返回 `NoSlot` 供 driver 稍后重试，不传则用实例的 `session_wait_timeout`（默认 600 秒） |
| `step(episode_id, tool_name, arguments)` | 执行一个工具调用，返回 `StepResult` |
| `step_batch(episode_id, calls)` | 同一 session 内批量执行，一次 RPC |
| `run_script(episode_id, source, interpreter='python', timeout=None, cap_memory=True)` | 在 episode 的工作区执行整段脚本，返回 `(exit_code, output)`；`interpreter` 可为 `'python'` 或 `'shell'` |
| `close(episode_id)` | 关闭 session，返回 episode 的累计奖励；没有奖励时返回 `None` |
| `workspace(episode_id)` / `snapshot(episode_id)` | 当前工作区路径 / 工作区文件快照 |
| `shutdown()` | 关闭全部 session |
| `tools()` | 暴露给模型的工具 schema 列表 |

没有 session 的 `episode_id` 调用抛 `SessionNotFound`。工具调用的文本解析由模板的 `parse_tool_call` 完成，`Env` 只执行已拆好的 `(tool_name, arguments)`。

子类实现 session 钩子 `_open(traj)`、`_step(state, tool_name, arguments)`、`_run_script(state, source, interpreter, timeout, cap_memory)`、`_close(state)`、`_workspace(state)` 与 `tools()`。`@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)` 装饰的内置环境按 `episode_id` 路由到持有该 session 的副本，多副本部署对调用方是同一个 env。

### StepResult

```python
@dataclass
class StepResult:
    observation: str = ''
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)
```

`close()` 返回的 episode 奖励是该 episode 全部 step 奖励之和。

## EnvTool

`EnvTool` 把 `Env` 的一个工具绑定到某个 episode 的 session，接入 `ToolManager` 与 `MultiTurnRollout`：

```python
from twinkle_agentic.envs.env_tool import EnvTool
from twinkle_agentic.tools.tool_manager import ToolManager

env_tools = EnvTool.from_env(env, episode_id)        # 为 env.tools() 的每个工具建一个 EnvTool
manager = ToolManager(env_tools)

# 工具名与 schema 由外部（如 agent 框架）决定时
env_tools = EnvTool.from_schemas(env, episode_id, schemas)
```

- `EnvTool(env, episode_id, tool_name='env_action', description=..., parameters=...)`：手动构造一个通用动作工具。
- `__call__(tool_name, arguments)`：调用 `env.step(episode_id, ...)`，把 `StepResult` 存到 `last_result`，返回 `observation`。
- `call_many(calls)`：经 `env.step_batch` 批量执行。
- `done`：最近一次 step 是否终止。
- `session`：`(env, episode_id)`，共享 session 的工具可以合并批量调用。

## LocalEnv

`LocalEnv` 在训练主机上运行，每个 episode 在 `root` 下有自己的工作目录，命令在新 session 的子进程里执行并限制地址空间。它和远程沙箱接口一致（`step` 接模型工具调用，`run_script` 接 verifier 脚本），任务代码不需要知道自己在哪种环境里被评测。

```python
from twinkle_agentic.envs import LocalEnv

env = LocalEnv(root='./envs', max_sessions=64, command_timeout=60, memory_limit_gb=2.0)
```

- root: 存放各 episode 工作目录的根目录，不传用临时目录；关闭 episode 时删除目录并结束其残留进程
- max_sessions: 本副本同时持有的 session 数
- command_timeout: 单条命令超时秒数
- memory_limit_gb: 单次调用允许的地址空间上限（GB），`None` 不限制
- envs: 注入子进程的环境变量

> `LocalEnv` 没有文件系统与网络隔离，路径检查只能防误操作，不能防恶意代码。不受信任的代码用 `AgentEnv` 或其他沙箱。

## OpenEnv：两种接入模式

[OpenEnv](https://github.com/meta-pytorch/OpenEnv) 的环境包同时提供 Environment 实现与 EnvClient 客户端，对应两种部署形态：

| | 嵌入式 `OpenEnv` | 服务端 `OpenEnvClient` |
|---|---|---|
| 环境运行位置 | 训练进程内直接实例化 Environment | 独立的 OpenEnv 服务进程或容器 |
| 通信 | 本地函数调用 | WebSocket 长连接，一个连接一个 session |
| 隔离 | 与训练进程共享内存与节点 | 进程级或容器级，可部署在独立机器 |
| 依赖 | 环境包装在训练节点 | 环境包装在环境节点 |
| 扩展 | `remote_group` 把 session 分到多个副本 | 服务端自身的并发 session 与多副本 |
| 适用 | 棋类、文本游戏等纯计算轻量环境 | 代码执行、需要隔离或独立扩缩的环境 |

### 嵌入式 OpenEnv

绕过 OpenEnv 的 FastAPI 服务，在进程内直接构造 Environment，没有网络开销：

```python
from twinkle_agentic.envs import OpenEnv

env = OpenEnv(
    env_name='openspiel_env',                  # 环境包名，自动发现 Environment / Action 类
    env_kwargs={'game_name': 'blackjack'},     # 传给 Environment 构造函数
    max_sessions=64,
    remote_group='env',                        # 可选：放到独立的 CPU DeviceGroup
)
result = env.reset(episode_id)
result = env.step(episode_id, 'play', {'action': 'hit'})
reward = env.close(episode_id)
```

| 参数 | 类型 | 说明 |
|---|---|---|
| `env_name` | `str` | OpenEnv 环境包名（如 `'coding_env'`），从 `<env_name>.server` 发现 `*Environment` 类，从包的 `__all__` 发现 `*Action` 类 |
| `env_cls` | `str` 或 class | 显式指定 Environment 类（`'module:ClassName'`），与 `env_name` 二选一 |
| `env_kwargs` | `Dict` | 传给 Environment 构造函数的参数 |
| `action_cls` | `str` 或 class | 显式指定 Action 类；省略时从 `env_name` 自动发现 |
| `action_mapper` | `Callable` | `(tool_name, arguments) -> action`，默认把工具参数直接作为 Action 字段 |
| `max_sessions` | `int` | 同时持有的 session 数上限，默认 64 |
| `session_wait_timeout` | `float` | `reset` 满员时的等待秒数，默认 600 |

`tools()` 优先用环境类自己声明的 `tools()`；OpenEnv 的 Environment 接口没有这个方法，内置环境也都不实现，此时退回用 Action 类的字段生成一个工具 schema，保证模型看到的参数与 `step` 接受的参数一致。模型需要看到真实动作名时，用 `EnvTool.from_schemas` 传入显式 schema。

### 服务端 OpenEnvClient

先在环境节点把 OpenEnv 环境跑成 WebSocket 服务（不需要 Docker）：

```bash
pip install openenv
pip install -e /path/to/OpenEnv/envs/coding_env
uvicorn coding_env.server.app:app --host 0.0.0.0 --port 8000 --workers 4
```

训练侧每个 episode 在服务端对应一个 WebSocket session 与一个独立的 Environment 实例：

```python
from twinkle_agentic.envs import OpenEnvClient

env = OpenEnvClient(
    env_name='coding_env',                 # 自动发现 EnvClient 子类与 Action 类
    base_url='http://10.0.0.5:8000',       # 也可用 OPENENV_BASE_URL 环境变量
    message_timeout_s=120,                 # 环境要跑长耗时代码时调大
)
env.reset(episode_id)
result = env.step(episode_id, 'run_python', {'code': 'print(1 + 1)'})
print(result.observation)                 # '2'
env.close(episode_id)
```

| 参数 | 类型 | 说明 |
|---|---|---|
| `env_name` | `str` | OpenEnv 环境包名，从中自动发现 `EnvClient` 子类与 `*Action` 类 |
| `env_cls` | `str` 或 class | 显式指定客户端类（`'module:ClassName'`），与 `env_name` 二选一 |
| `base_url` | `str` | 服务地址，`http(s)://` 或 `ws(s)://` 均可；缺省读 `OPENENV_BASE_URL`，也可以填负载均衡器地址 |
| `action_cls` | `str` 或 class | Action 类；省略时自动发现 |
| `action_mapper` | `Callable` | `(tool_name, arguments) -> action`，返回 Action 实例或字段字典 |
| `tools` | `List[ToolInfo]` | 暴露给模型的工具 schema，默认单个 `run_python(code)` |
| `reset_kwargs` | `Dict` | 转发给服务端 `reset()` 的参数（如 `repl_env` 的 `task_prompt` / `expected_answer`） |
| `connect_timeout_s` | `float` | WebSocket 连接超时，默认 10 |
| `message_timeout_s` | `float` | 单条消息超时，默认 120 |
| `client_kwargs` | `Dict` | 传给 OpenEnv 客户端构造函数的额外参数 |
| `max_sessions` | `int` | 同时持有的 session 数上限，默认 64 |

补充能力：

- `register_tool(tool_info, handler)`：注册一个在客户端本地执行的工具，不发往服务端；`handler(session, arguments) -> str`。典型用途是 `submit_solution` 这类记账工具，把模型的答案存到 session 上供训练循环后续打分。同名工具覆盖默认工具。
- `execute(episode_id, action)`：直接发送动作并返回服务端原始 `StepResult`，可读 `exit_code` 等结构化字段。

**容量与并发**：服务端必须能容纳全部并发 session，环境类需声明 `SUPPORTS_CONCURRENT_SESSIONS = True`，`create_app(..., max_concurrent_envs=N)` 要够大，否则多出的连接被拒绝。上限按 worker 进程生效，总容量为 `workers × max_concurrent_envs`。OpenEnv 自带的 `coding_env` 把 `SUPPORTS_CONCURRENT_SESSIONS` 留在保守默认值，需要子类化后打开。

## AgentEnv：Firecracker microVM 沙箱

`AgentEnv` 通过 E2B SDK 操作远端沙箱，既可连接 **E2B 官方云服务**，也可连接自建的 [AgentENV](https://github.com/kvcache-ai/AgentENV)。官方服务不要求你部署 AgentENV gateway，也不要求客户端具备 KVM。每个 episode 一个沙箱，`reset` 从已清空的沙箱中取一个或从模板新建，`step` 在沙箱内执行工具，`close` 清空工作区并把沙箱留给下一个 episode（不能清空的沙箱被销毁）。episode 的全部操作都在 `workspace` 下进行，`run_script` 也在那里运行，verifier 可以看到 episode 实际写入的文件系统。

与 OpenEnv 适配器的差异：

| | `OpenEnvClient` | `AgentEnv` |
|---|---|---|
| 隔离 | 取决于环境服务的部署 | 由沙箱 provider 提供 |
| 执行器 | 取决于具体环境，如游戏或代码执行器 | 沙箱中的真实进程 |
| 单环境内存 | 取决于环境实现 | 取决于 provider / 模板配置 |
| 文件 / pip / 子进程 | 取决于环境实现和暴露的工具 | SDK 提供这些能力 |
| 传输 | 长连接 WebSocket | HTTP（E2B SDK）|
| 前置条件 | 一个 OpenEnv 服务 | 官方 E2B 账户和密钥，或自建 AgentENV 服务和模板 |

OpenEnv 的 `coding_env` 底层是 smolagents 的 `LocalPythonExecutor`，**一个 AST 解释器，而非操作系统级沙箱**。它对 `decorator_list` 没有任何处理，**装饰器会被静默忽略**——`@patch` 不生效、测试不报错，reward 产出一个形式正常的错误数值，这类隐形错误比崩溃难以定位。它适用于约束「仅允许 import 白名单」，不适用于执行对抗性代码。当测试依赖装饰器，或模型需要写文件、装包、开子进程时，用 `AgentEnv`。

### 连接 E2B 官方服务

在仓库根目录选择 `e2b` 可选依赖，它会一起安装已验证版本的 E2B SDK 和读取 `.env` 所需的 `python-dotenv`：

```bash
pip install -e '.[e2b]'
```

在运行目录的 `.env` 中设置密钥，文件不要提交到 Git：

```dotenv
E2B_API_KEY=your_e2b_api_key
```

使用官方服务时保持 `E2B_API_URL`、`E2B_SANDBOX_URL`、`E2B_DOMAIN` 未设置，也不要传 `api_url` / `sandbox_url`，由 SDK 选择地址。

先单独检查“创建 → 执行 → 释放”，这一步不需要 Twinkle 训练服务或 GPU：

```python
from dotenv import load_dotenv
from twinkle_agentic.envs import AgentEnv

load_dotenv('.env')
env = AgentEnv(template='base', workspace='/home/user/twinkle', sandbox_timeout=180)
episode_id = 'smoke'
try:
    env.reset(episode_id)
    code, output = env.run_script(episode_id, 'print("hello from E2B")')
    if code != 0:
        raise RuntimeError(output)
    print(output.strip())
finally:
    env.close(episode_id)
```

官方 `base` 模板以普通用户运行，示例使用可写的 `/home/user/twinkle`；不要直接沿用自建 AgentENV 示例的 `/workspace`。初始化目录或 `setup_commands` 失败会抛出异常（沙箱随即被销毁），调用方仍负责关闭已创建的 session。

连通后，可运行 [客户端指引中的 E2B Blackjack 多轮训练示例](../../使用指引/服务端和客户端/Twinkle客户端.md)。它为每条轨迹创建一个 sandbox，游戏程序在 sandbox 中运行；训练和策略发布仍由 Twinkle 服务执行。

### 连接自建 AgentENV

这条路径才需要预先部署 AgentENV、构建模板（例如 `aenv pull ubuntu:22.04 --name my-env`），并安装兼容的 E2B SDK。模板名、端点和鉴权以你自己的部署为准；不要将这些配置套用到 E2B 官方云。

```python
from twinkle_agentic.envs import AgentEnv

env = AgentEnv(
    template='my-env',                     # 预先用 aenv CLI 构建的模板
    api_url='http://10.0.0.5:8000',        # server 或 gateway；缺省读 E2B_API_URL
    sandbox_timeout=600,                   # 需大于单个 episode 加测试回放的耗时
)
episode_id = 'demo'
try:
    env.reset(episode_id)                  # 取一个空闲沙箱或新建，由 scheduler 选节点
    result = env.step(episode_id, 'run_command', {'command': 'python -c "print(1 + 1)"'})
    print(result.observation)              # '2'
finally:
    env.close(episode_id)
```

| 参数 | 类型 | 说明 |
|---|---|---|
| `template` | `str` | provider 的模板名或 ID，必填。官方示例使用 `base`；自建 AgentENV 使用自行构建的模板 |
| `api_url` | `str` | 自建 server / gateway 的基础 URL；省略时交给 SDK 读环境变量或用官方默认地址 |
| `api_key` | `str` | 显式参数优先，再读 `E2B_API_KEY`。适配器保留 `'dummy'` 回退（并关掉 SDK 的密钥格式校验），但官方 E2B 必须使用真实有效密钥；自建部署的鉴权由其配置决定 |
| `sandbox_url` | `str` | 沙箱 gateway 的服务地址，用于它与 API 不在同一主机的部署；缺省等于 `api_url` |
| `workspace` | `str` | episode 的工作目录，默认 `/workspace` |
| `max_sessions` | `int` | 同时持有的沙箱数上限，默认 64 |
| `sandbox_timeout` | `int` | 传给 provider 的沙箱超时秒数，默认 300。暂停或终止行为由 provider 决定，不应假设都能自动恢复；程序应主动 `close()` |
| `command_timeout` | `int` | 单条命令超时秒数，默认 120 |
| `setup_commands` | `List[str]` | 每次 `reset` 后执行一次的命令，输出作为 reset 的观测 |
| `sandbox_envs` | `Dict[str, str]` | 注入沙箱的环境变量 |
| `metadata` | `Dict[str, str]` | 沙箱元数据，在 list 接口中可见，适合标记运行名或轨迹 id |
| `refresh_timeout` | `bool` | 每次 step 后延长超时，默认 `True`，避免长 episode 中途到期 |
| `include_default_tools` | `bool` | 是否暴露内置的 `run_command` / `write_file` / `read_file`，默认 `True` |
| `pre_tool_call` | `Callable` | 工具调用前的钩子 `(tool_name, arguments) -> Optional[str]`，返回非空字符串时跳过执行并把它作为观测 |
| `session_wait_timeout` | `float` | `reset` 满员时的等待秒数，默认 600 |

### 注册任务工具

AgentENV 服务端本身不定义工具，仅提供能力原语（任意命令执行、文件读写、端口代理），因此工具完全是客户端概念，有两种注册方式：

```python
# 1. shell 命令模板，只用工具参数格式化（命令默认在 workspace 下执行）
env.register_command_tool(
    {'type': 'function', 'function': {
        'name': 'run_tests',
        'description': '运行任务测试集。',
        'parameters': {'type': 'object',
                       'properties': {'test_file': {'type': 'string'}},
                       'required': ['test_file']}}},
    'pytest {test_file} -x -q')

# 2. 任意 Python handler：handler(sandbox, arguments) -> str
def _submit(sandbox, arguments):
    sandbox.submitted_code = arguments.get('code', '')
    return 'Solution submitted.'

env.register_tool(submit_schema, _submit)
```

模板里缺少的参数不会抛异常，而是返回一条提示缺失参数的观测。`sandbox` 是 episode 的 `AgentSandbox`，`run_command(arguments)` 可在自定义 handler 内复用：非零退出码不抛异常，stdout、stderr 与退出码格式化进 observation，让模型能针对失败做出反应；`sandbox.sandbox_id` 是当前沙箱 id。注册的工具名与内置工具冲突时覆盖内置工具。设置 `include_default_tools=False` 隐藏内置工具，让动作空间与任务精确对齐，保证奖励归因清晰。

**错误处理与奖励**：`AgentEnv.step` 把常规工具错误作为观测返回，让模型有机会恢复（重试次数由 rollout 的 `max_turns` 约束）；初始化失败则直接抛出。任务环境还应区分模型的无效操作与基础设施失败：E2B Blackjack 示例在游戏进程失败时抛错中止训练，不会把它当作零奖励。沙箱本身不产生奖励，用独立的奖励函数给轨迹打分，或子类化覆盖 `_step` 返回 `StepResult.reward`。观测默认截断到 32K 字符，避免失控的命令输出冲爆上下文。

**并发**：`AgentEnv` 由 `@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)` 装饰，每条并发轨迹一个 session，沙箱本身的调度由所连接的 provider 服务管理。`reset` 是同步网络调用，创建耗时应计入控制线程开销，不计作模型生成时间。容量取决于 provider 的并发、内存和费用额度，自建 AgentENV 还需核对模板的内存配置。部署步骤见 [Agentic RL 部署与训练](../../使用指引/Agentic%20RL部署与训练.md)。

## 实现自定义环境

继承 `Env` 实现 session 钩子：

```python
from twinkle_agentic.envs.base import Env, StepResult

class CodeExecutionEnv(Env):

    def _open(self, trajectory):
        self._sandbox = create_sandbox()
        return {'sandbox': self._sandbox}, StepResult(observation='沙箱已就绪。')

    def _step(self, state, tool_name, arguments):
        code = arguments.get('code', '')
        output = state['sandbox'].run(code)
        return StepResult(
            observation=output,
            reward=1.0 if 'error' not in output.lower() else 0.0,
            done=False,
        )

    def _close(self, state):
        state['sandbox'].cleanup()

    def tools(self):
        return [{
            'type': 'function',
            'function': {
                'name': 'execute_code',
                'description': '运行 Python 代码。',
                'parameters': {
                    'type': 'object',
                    'properties': {'code': {'type': 'string'}},
                    'required': ['code'],
                },
            },
        }]
```

环境在多副本上运行时加 `@remote_class(max_concurrency=...)`；`_open` / `_step` / `_close` 在持有 session 的副本上执行，状态只在副本内存活。
