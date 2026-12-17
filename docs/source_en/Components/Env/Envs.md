# Execution environments (Envs)

The Envs module provides execution environments for Agentic RL: the model calls tools during a multi-turn rollout, and the environment executes the tools and returns observations and rewards. Four environments are built in:

| Class | Runs in | Isolation | Suited for |
|---|---|---|---|
| `LocalEnv` | Subprocess on the training host | New session + address-space limit, no file-system or network isolation | Pure-computation checks with a few asserts |
| `OpenEnv` | OpenEnv's Environment instantiated directly in the training process | None | Lightweight environments such as board games and text games |
| `OpenEnvClient` | WebSocket session of a standalone OpenEnv service | Process or container level | Environments that need isolation or independent scaling, such as code execution |
| `AgentEnv` | AgentENV / E2B microVM sandbox | Virtual-machine level | Tasks that need to write files, install packages, or spawn subprocesses |

## Env base class

One `Env` component serves multiple episodes at the same time, and each episode is a session keyed by `episode_id`:

```python
from twinkle_agentic.envs.base import Env, StepResult

env = SomeEnv(max_sessions=64, remote_group='env')
result = env.reset(episode_id)                    # open the session and return the first observation; waits when full
result = env.step(episode_id, tool_name, arguments)
code, out = env.run_script(episode_id, source)    # the verifier's script, executed in the same session
reward = env.close(episode_id)                    # returns the episode's cumulative reward and releases the session
```

| Method | Description |
|---|---|
| `reset(episode_id, traj=None, wait=None)` | Opens the episode's session; if a session with the same id already exists, it is closed first. `wait` overrides the wait policy for this call: a positive number waits at most that many seconds and then raises `TimeoutError`, `None` waits forever, `0` returns `NoSlot` immediately for the driver to retry later; when not passed, the instance's `session_wait_timeout` is used (600 seconds by default) |
| `step(episode_id, tool_name, arguments)` | Executes one tool call and returns a `StepResult` |
| `step_batch(episode_id, calls)` | Executes a batch within the same session in one RPC |
| `run_script(episode_id, source, interpreter='python', timeout=None, cap_memory=True)` | Runs a whole script in the episode's workspace and returns `(exit_code, output)`; `interpreter` can be `'python'` or `'shell'` |
| `close(episode_id)` | Closes the session and returns the episode's cumulative reward; returns `None` when there is no reward |
| `workspace(episode_id)` / `snapshot(episode_id)` | Current workspace path / snapshot of the workspace files |
| `shutdown()` | Closes all sessions |
| `tools()` | List of tool schemas exposed to the model |

Calling with an `episode_id` that has no session raises `SessionNotFound`. Text parsing of tool calls is done by the template's `parse_tool_call`; `Env` only executes the already split `(tool_name, arguments)`.

A subclass implements the session hooks `_open(traj)`, `_step(state, tool_name, arguments)`, `_run_script(state, source, interpreter, timeout, cap_memory)`, `_close(state)`, `_workspace(state)`, and `tools()`. Built-in environments decorated with `@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)` route by `episode_id` to the replica holding that session, so a multi-replica deployment looks like the same env to the caller.

### StepResult

```python
@dataclass
class StepResult:
    observation: str = ''
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)
```

The episode reward returned by `close()` is the sum of all step rewards of that episode.

## EnvTool

`EnvTool` binds one tool of an `Env` to a specific episode's session and plugs into `ToolManager` and `MultiTurnRollout`:

```python
from twinkle_agentic.envs.env_tool import EnvTool
from twinkle_agentic.tools.tool_manager import ToolManager

env_tools = EnvTool.from_env(env, episode_id)        # build one EnvTool for each tool in env.tools()
manager = ToolManager(env_tools)

# when the tool names and schemas are decided externally (e.g. by an agent framework)
env_tools = EnvTool.from_schemas(env, episode_id, schemas)
```

- `EnvTool(env, episode_id, tool_name='env_action', description=..., parameters=...)`: manually builds a generic action tool.
- `__call__(tool_name, arguments)`: calls `env.step(episode_id, ...)`, stores the `StepResult` in `last_result`, and returns `observation`.
- `call_many(calls)`: executes a batch through `env.step_batch`.
- `done`: whether the most recent step terminated.
- `session`: `(env, episode_id)`; tools sharing a session can merge their batch calls.

## LocalEnv

`LocalEnv` runs on the training host. Each episode has its own working directory under `root`, and commands run in a subprocess in a new session with an address-space limit. It has the same interface as the remote sandboxes (`step` takes model tool calls and `run_script` takes verifier scripts), so task code does not need to know which kind of environment it is being evaluated in.

```python
from twinkle_agentic.envs import LocalEnv

env = LocalEnv(root='./envs', max_sessions=64, command_timeout=60, memory_limit_gb=2.0)
```

- root: root directory holding each episode's working directory; a temporary directory is used when not passed. Closing an episode deletes the directory and ends its leftover processes
- max_sessions: number of sessions held at the same time by this replica
- command_timeout: timeout in seconds for a single command
- memory_limit_gb: address-space limit in GB allowed per call; `None` means no limit
- envs: environment variables injected into the subprocess

> `LocalEnv` has no file-system or network isolation. Its path checks only guard against mistakes, not against malicious code. Use `AgentEnv` or another sandbox for untrusted code.

## OpenEnv: two integration modes

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment package provides both an Environment implementation and an EnvClient client, which correspond to two deployment shapes:

| | Embedded `OpenEnv` | Server-side `OpenEnvClient` |
|---|---|---|
| Where the environment runs | Environment instantiated directly in the training process | A standalone OpenEnv service process or container |
| Communication | Local function call | Persistent WebSocket connection, one connection per session |
| Isolation | Shares memory and node with the training process | Process or container level; can be deployed on a separate machine |
| Dependencies | Environment packaged on the training node | Environment packaged on the environment node |
| Scaling | `remote_group` spreads sessions over multiple replicas | The server's own concurrent sessions and multiple replicas |
| Suited for | Pure-computation lightweight environments such as board games and text games | Code execution and other environments that need isolation or independent scaling |

### Embedded OpenEnv

Bypasses OpenEnv's FastAPI service and constructs the Environment directly in-process, with no network overhead:

```python
from twinkle_agentic.envs import OpenEnv

env = OpenEnv(
    env_name='openspiel_env',                  # environment package name; the Environment / Action classes are discovered automatically
    env_kwargs={'game_name': 'blackjack'},     # passed to the Environment constructor
    max_sessions=64,
    remote_group='env',                        # optional: place it on a separate CPU DeviceGroup
)
result = env.reset(episode_id)
result = env.step(episode_id, 'play', {'action': 'hit'})
reward = env.close(episode_id)
```

| Parameter | Type | Description |
|---|---|---|
| `env_name` | `str` | OpenEnv environment package name (e.g. `'coding_env'`); the `*Environment` class is discovered from `<env_name>.server` and the `*Action` class from the package's `__all__` |
| `env_cls` | `str` or class | Explicitly specifies the Environment class (`'module:ClassName'`); choose one of this and `env_name` |
| `env_kwargs` | `Dict` | Arguments passed to the Environment constructor |
| `action_cls` | `str` or class | Explicitly specifies the Action class; discovered from `env_name` when omitted |
| `action_mapper` | `Callable` | `(tool_name, arguments) -> action`; by default the tool arguments are used directly as the Action fields |
| `max_sessions` | `int` | Upper bound on sessions held at the same time. Default 64 |
| `session_wait_timeout` | `float` | Seconds to wait when `reset` finds the pool full. Default 600 |

`tools()` prefers the `tools()` declared by the environment class itself; the OpenEnv Environment interface has no such method and none of the built-in environments implement it, in which case it falls back to generating one tool schema from the Action class fields, so that the parameters the model sees match the parameters `step` accepts. When the model needs to see real action names, pass explicit schemas with `EnvTool.from_schemas`.

### Server-side OpenEnvClient

First run the OpenEnv environment as a WebSocket service on the environment node (Docker is not required):

```bash
pip install openenv
pip install -e /path/to/OpenEnv/envs/coding_env
uvicorn coding_env.server.app:app --host 0.0.0.0 --port 8000 --workers 4
```

On the training side, each episode corresponds to one WebSocket session and one independent Environment instance on the server:

```python
from twinkle_agentic.envs import OpenEnvClient

env = OpenEnvClient(
    env_name='coding_env',                 # the EnvClient subclass and Action class are discovered automatically
    base_url='http://10.0.0.5:8000',       # the OPENENV_BASE_URL environment variable also works
    message_timeout_s=120,                 # raise it when the environment runs long-running code
)
env.reset(episode_id)
result = env.step(episode_id, 'run_python', {'code': 'print(1 + 1)'})
print(result.observation)                 # '2'
env.close(episode_id)
```

| Parameter | Type | Description |
|---|---|---|
| `env_name` | `str` | OpenEnv environment package name; the `EnvClient` subclass and `*Action` class are discovered from it automatically |
| `env_cls` | `str` or class | Explicitly specifies the client class (`'module:ClassName'`); choose one of this and `env_name` |
| `base_url` | `str` | Service address; `http(s)://` or `ws(s)://` both work. Reads `OPENENV_BASE_URL` when omitted; a load balancer address can be used too |
| `action_cls` | `str` or class | Action class; discovered automatically when omitted |
| `action_mapper` | `Callable` | `(tool_name, arguments) -> action`, returning an Action instance or a dict of fields |
| `tools` | `List[ToolInfo]` | Tool schemas exposed to the model; by default a single `run_python(code)` |
| `reset_kwargs` | `Dict` | Arguments forwarded to the server's `reset()` (e.g. `task_prompt` / `expected_answer` for `repl_env`) |
| `connect_timeout_s` | `float` | WebSocket connection timeout. Default 10 |
| `message_timeout_s` | `float` | Per-message timeout. Default 120 |
| `client_kwargs` | `Dict` | Extra arguments passed to the OpenEnv client constructor |
| `max_sessions` | `int` | Upper bound on sessions held at the same time. Default 64 |

Additional capabilities:

- `register_tool(tool_info, handler)`: registers a tool that executes locally on the client and is not sent to the server; `handler(session, arguments) -> str`. A typical use is bookkeeping tools such as `submit_solution`, which store the model's answer on the session for the training loop to score later. A tool with the same name overrides the default tool.
- `execute(episode_id, action)`: sends an action directly and returns the server's raw `StepResult`, so structured fields such as `exit_code` can be read.

**Capacity and concurrency**: the server must be able to hold all concurrent sessions. The environment class needs to declare `SUPPORTS_CONCURRENT_SESSIONS = True`, and `create_app(..., max_concurrent_envs=N)` must be large enough, otherwise extra connections are rejected. The limit applies per worker process, and the total capacity is `workers × max_concurrent_envs`. OpenEnv's own `coding_env` leaves `SUPPORTS_CONCURRENT_SESSIONS` at a conservative default and needs to be subclassed to turn it on.

## AgentEnv: Firecracker microVM sandbox

`AgentEnv` operates remote sandboxes through the E2B SDK. It can connect to the **official E2B cloud service** or to a self-hosted [AgentENV](https://github.com/kvcache-ai/AgentENV). The official service does not require you to deploy an AgentENV gateway, nor does it require KVM on the client. There is one sandbox per episode: `reset` takes one from the already cleaned sandboxes or creates a new one from the template, `step` executes tools inside the sandbox, and `close` cleans the workspace and leaves the sandbox for the next episode (a sandbox that cannot be cleaned is destroyed). All operations of an episode take place under `workspace`, where `run_script` also runs, so the verifier sees the file system the episode actually wrote.

Differences from the OpenEnv adapters:

| | `OpenEnvClient` | `AgentEnv` |
|---|---|---|
| Isolation | Depends on how the environment service is deployed | Provided by the sandbox provider |
| Executor | Depends on the specific environment, e.g. a game or code executor | A real process inside the sandbox |
| Memory per environment | Depends on the environment implementation | Depends on the provider / template configuration |
| Files / pip / subprocesses | Depends on the environment implementation and the exposed tools | Provided by the SDK |
| Transport | Persistent WebSocket | HTTP (E2B SDK) |
| Prerequisites | One OpenEnv service | An official E2B account and key, or a self-hosted AgentENV service and templates |

Under the hood, OpenEnv's `coding_env` is smolagents' `LocalPythonExecutor`, **an AST interpreter, not an operating-system-level sandbox**. It has no handling for `decorator_list` at all, so **decorators are silently ignored**: `@patch` has no effect, the tests do not fail, and the reward comes out as a well-formed wrong number. This kind of invisible error is harder to locate than a crash. It suits the constraint "only allow imports from a whitelist" and does not suit executing adversarial code. Use `AgentEnv` when the tests depend on decorators, or when the model needs to write files, install packages, or spawn subprocesses.

### Connect to the official E2B service

From the repository root, select the `e2b` optional dependency, which also installs a verified version of the E2B SDK and the `python-dotenv` needed to read `.env`:

```bash
pip install -e '.[e2b]'
```

Set the key in `.env` under the run directory, and do not commit the file to Git:

```dotenv
E2B_API_KEY=your_e2b_api_key
```

When using the official service, leave `E2B_API_URL`, `E2B_SANDBOX_URL`, and `E2B_DOMAIN` unset, and do not pass `api_url` / `sandbox_url`; let the SDK choose the address.

First check "create → execute → release" on its own; this step needs neither the Twinkle training service nor a GPU:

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

The official `base` template runs as a normal user, and the example uses the writable `/home/user/twinkle`; do not reuse the `/workspace` from the self-hosted AgentENV examples. A failed directory initialization or `setup_commands` raises an exception (the sandbox is destroyed right away), and the caller is still responsible for closing a session that was created.

Once connectivity is confirmed, you can run the [E2B Blackjack multi-turn training example in the client guide](../../Usage%20Guide/Server%20and%20Client/Twinkle-Client.md). It creates one sandbox per trajectory and runs the game program inside the sandbox; training and policy publishing are still done by the Twinkle service.

### Connect to self-hosted AgentENV

This is the path that requires deploying AgentENV and building templates in advance (for example `aenv pull ubuntu:22.04 --name my-env`), and installing a compatible E2B SDK. Template names, endpoints, and authentication follow your own deployment; do not apply these settings to the official E2B cloud.

```python
from twinkle_agentic.envs import AgentEnv

env = AgentEnv(
    template='my-env',                     # a template built beforehand with the aenv CLI
    api_url='http://10.0.0.5:8000',        # server or gateway; reads E2B_API_URL when omitted
    sandbox_timeout=600,                   # must exceed the duration of one episode plus the test replay
)
episode_id = 'demo'
try:
    env.reset(episode_id)                  # take an idle sandbox or create one; the scheduler picks the node
    result = env.step(episode_id, 'run_command', {'command': 'python -c "print(1 + 1)"'})
    print(result.observation)              # '2'
finally:
    env.close(episode_id)
```

| Parameter | Type | Description |
|---|---|---|
| `template` | `str` | Template name or ID of the provider; required. The official example uses `base`; a self-hosted AgentENV uses a template you built yourself |
| `api_url` | `str` | Base URL of the self-hosted server / gateway; when omitted, the SDK reads the environment variable or uses the official default address |
| `api_key` | `str` | An explicit argument takes priority, then `E2B_API_KEY` is read. The adapter keeps a `'dummy'` fallback (and turns off the SDK's key format check), but the official E2B must use a real valid key; authentication of a self-hosted deployment is decided by its configuration |
| `sandbox_url` | `str` | Service address of the sandbox gateway, for deployments where it is not on the same host as the API; defaults to `api_url` |
| `workspace` | `str` | Working directory of the episode. Default `/workspace` |
| `max_sessions` | `int` | Upper bound on sandboxes held at the same time. Default 64 |
| `sandbox_timeout` | `int` | Sandbox timeout in seconds passed to the provider. Default 300. Pause or terminate behavior is decided by the provider, and you should not assume everything can be resumed automatically; the program should call `close()` explicitly |
| `command_timeout` | `int` | Timeout in seconds for a single command. Default 120 |
| `setup_commands` | `List[str]` | Commands run once after each `reset`; their output serves as the reset observation |
| `sandbox_envs` | `Dict[str, str]` | Environment variables injected into the sandbox |
| `metadata` | `Dict[str, str]` | Sandbox metadata, visible through the list interface; suitable for tagging the run name or trajectory id |
| `refresh_timeout` | `bool` | Extends the timeout after each step. Default `True`, so that long episodes do not expire midway |
| `include_default_tools` | `bool` | Whether to expose the built-in `run_command` / `write_file` / `read_file`. Default `True` |
| `pre_tool_call` | `Callable` | Hook before a tool call, `(tool_name, arguments) -> Optional[str]`; a non-empty return string skips execution and is used as the observation |
| `session_wait_timeout` | `float` | Seconds to wait when `reset` finds the pool full. Default 600 |

### Register task tools

The AgentENV server does not define tools itself; it only provides capability primitives (arbitrary command execution, file read/write, port proxying). Tools are therefore purely a client concept, and there are two ways to register them:

```python
# 1. a shell command template, formatted with the tool arguments only (commands run under workspace by default)
env.register_command_tool(
    {'type': 'function', 'function': {
        'name': 'run_tests',
        'description': '运行任务测试集。',
        'parameters': {'type': 'object',
                       'properties': {'test_file': {'type': 'string'}},
                       'required': ['test_file']}}},
    'pytest {test_file} -x -q')

# 2. an arbitrary Python handler: handler(sandbox, arguments) -> str
def _submit(sandbox, arguments):
    sandbox.submitted_code = arguments.get('code', '')
    return 'Solution submitted.'

env.register_tool(submit_schema, _submit)
```

A parameter missing from the template does not raise; it returns an observation saying which parameter is missing. `sandbox` is the episode's `AgentSandbox`, and `run_command(arguments)` can be reused inside a custom handler: a non-zero exit code does not raise, and stdout, stderr, and the exit code are formatted into the observation so the model can react to the failure; `sandbox.sandbox_id` is the current sandbox id. A registered tool that conflicts with a built-in tool name overrides the built-in one. Set `include_default_tools=False` to hide the built-in tools, so the action space aligns exactly with the task and reward attribution stays clear.

**Error handling and rewards**: `AgentEnv.step` returns ordinary tool errors as observations so the model gets a chance to recover (the retry count is bounded by the rollout's `max_turns`); an initialization failure is raised directly. A task environment should also distinguish the model's invalid operations from infrastructure failures: the E2B Blackjack example raises and aborts training when the game process fails, instead of treating it as zero reward. The sandbox itself produces no reward; score the trajectory with a separate reward function, or subclass and override `_step` to return `StepResult.reward`. Observations are truncated to 32K characters by default, so that runaway command output does not blow up the context.

**Concurrency**: `AgentEnv` is decorated with `@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)`, with one session per concurrent trajectory; scheduling of the sandboxes themselves is managed by the connected provider service. `reset` is a synchronous network call, and its creation time counts as control-thread overhead, not as model generation time. Capacity depends on the provider's concurrency, memory, and billing quota; for a self-hosted AgentENV, also check the template's memory configuration. Deployment steps are in [Agentic RL deployment and training](../../Usage%20Guide/Agentic-RL-Deployment-and-Training.md).

## Implement a custom environment

Subclass `Env` and implement the session hooks:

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

When the environment runs on multiple replicas, add `@remote_class(max_concurrency=...)`; `_open` / `_step` / `_close` execute on the replica holding the session, and state lives only in the replica's memory.
