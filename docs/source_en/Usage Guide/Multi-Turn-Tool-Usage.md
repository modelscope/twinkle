# Multi-Turn Tool Usage Guide

This page walks through four ways to use `MultiTurnRollout`, from the simplest to the most involved: an external API, a local sampler, environment tools, and a harness-driven agent program. For component details, see [Rollout](../Components/Rollout/Rollout.md), [Tools](../Components/Tool/Tools.md), [Envs](../Components/Env/Envs.md), and [Protocol](../Components/Protocol/Protocol.md).

## Quick start: API-based rollout

To run multi-turn tool calling against an OpenAI-compatible API, the only thing you need locally is a template that encodes the API replies into training-side tokens:

```python
from twinkle.template import Template
from twinkle.data_format.sampling import SamplingParams
from twinkle_agentic.protocol.openai import OpenAI
from twinkle_agentic.protocol.api_sampler import APISampler
from twinkle_agentic.tools.base import Tool
from twinkle_agentic.tools.tool_manager import ToolManager
from twinkle_agentic.rollout import MultiTurnRollout

# 1. Define the tool
class WeatherTool(Tool):
    def __call__(self, tool_name, arguments):
        city = arguments.get('city', '未知')
        return f'{city}的天气：晴，25°C。'

    def tool_info(self):
        return {
            'type': 'function',
            'function': {
                'name': 'get_weather',
                'description': '获取城市的当前天气。',
                'parameters': {
                    'type': 'object',
                    'properties': {'city': {'type': 'string', 'description': '城市名称。'}},
                    'required': ['city'],
                },
            },
        }

# 2. Tool manager, API client, and template
manager = ToolManager([WeatherTool()])
api = OpenAI(model='qwen3.5-32b', base_url='http://localhost:8000/v1', concurrency=8)
template = Template(model_id='Qwen/Qwen3.5-32B')
sampler = APISampler(api, template, appended_as='demonstration')

# 3. Rollout
rollout = MultiTurnRollout(
    sampler,
    template=template,
    tool_manager=manager,
    sampling_params=SamplingParams(temperature=0.7, max_tokens=2048),
    max_turns=6,
)

# 4. Trajectory: episode_id is optional; a uuid is generated when omitted
trajectories = [{'episode_id': 'ep-1', 'messages': [{'role': 'user', 'content': '北京今天天气怎么样？'}]}]

# 5. Run
results = rollout(trajectories)
for r in results:
    print(f"轮次: {r['turns']}, 停止原因: {r['stop_reason']}")
    for msg in r['messages']:
        print(f"  [{msg['role']}] {msg.get('content', '')[:100]}")
```

API turns have no rollout log probability: turns with `appended_as='demonstration'` take part in SFT and are skipped by GRPO; turns with `'context'` do not take part in training.

## Training integration: sampler-based rollout

RL training uses a twinkle sampler, and the rollout outputs trainable trajectories that carry `input_ids`, `labels`, and `logprobs`:

```python
rollout = MultiTurnRollout(
    sampler=vllm_sampler,                      # vLLMSampler; sample must declare enable_continous_work
    template=template,
    tool_manager=manager,
    sampling_params=SamplingParams(temperature=0.7, max_tokens=4096),
    max_turns=6,
    max_trajectory_tokens=8192,
    adapter_path=None, use_base_model=False,  # weights used for each generation
)

results = rollout(batch_trajectories)
# each trajectory contains input_ids / labels / completion_mask / logprobs / turns / stop_reason
```

The `step` of the same episode is routed by `episode_id` to the replica that holds it, so when the driver advances step by step, it only needs to pass back the first row returned last time.

## Use an environment as tools

An environment is attached to `ToolManager` through `EnvTool` after it is bound to the session of an episode. The `Env` subclass implements the session hooks, and the base class manages sessions by `episode_id`:

```python
from twinkle_agentic.envs.base import Env, StepResult
from twinkle_agentic.envs.env_tool import EnvTool
from twinkle_agentic.tools.tool_manager import ToolManager

class CodeEnv(Env):
    def _open(self, trajectory):
        return {}, StepResult(observation='沙箱已就绪。')

    def _step(self, state, tool_name, arguments):
        code = arguments.get('code', '')
        result = execute_in_sandbox(code)
        return StepResult(observation=result, reward=1.0, done=False)

    def _close(self, state):
        pass

    def tools(self):
        return [{
            'type': 'function',
            'function': {
                'name': 'run_python',
                'description': '执行 Python 代码。',
                'parameters': {
                    'type': 'object',
                    'properties': {'code': {'type': 'string'}},
                    'required': ['code'],
                },
            },
        }]

# the more common approach: pass the env to the rollout, which binds the env tools per episode
env = CodeEnv()
rollout = MultiTurnRollout(sampler, template=template, env=env, tool_manager=manager, max_turns=10)
```

Inside the rollout, `EnvTool.from_env(env, episode_id, tool_infos)` runs for each episode. The environment tools join that episode's tool set together with the shared `tool_manager`, and the environment tools of the same session are merged into one `Env.step_batch` per turn.

When you need to bridge manually:

```python
env_tools = EnvTool.from_env(env, episode_id)       # one EnvTool per tool in env.tools()
env_tools = EnvTool.from_schemas(env, episode_id, schemas)   # tool names and schemas defined externally
manager = ToolManager(env_tools)
```

## Use OpenEnv environments

The embedded `OpenEnv` instantiates the environment directly inside the training process. `OpenEnvClient` connects to a running OpenEnv service, with one WebSocket session on the server per episode:

```python
from twinkle_agentic.envs import OpenEnv, OpenEnvClient

# embedded: no isolation, zero network overhead
env = OpenEnv(env_name='openspiel_env', env_kwargs={'game_name': 'blackjack'}, remote_group='env')

# server: isolated, environment packages installed only on the environment node
env = OpenEnvClient(
    env_name='coding_env',
    base_url='http://localhost:8000',
    tools=[{'type': 'function', 'function': {
        'name': 'run_python', 'description': '在远程解释器中执行 Python 代码。',
        'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}, 'required': ['code']}}}],
)
rollout = MultiTurnRollout(sampler, template=template, env=env, max_turns=10)
```

For a full comparison of the two modes, see [Environments](../Components/Env/Envs.md).

## Per-trajectory tool state

`tool_manager` is shared by all episodes, and the rollout makes one copy per episode. When a tool object holds episode-level mutable state, the state must be isolated per episode: keep the state in the session state of the `Env`, or have the tool store it keyed by `episode_id`. When each episode needs a different tool set, provide tools per episode with `response_callback` or `env`, rather than passing a list of managers per trajectory.

## Harness: external agent programs

Hand the episode over to an external CLI agent (such as codex or ms_agent) to drive; the rollout only answers its requests:

```python
from twinkle_agentic.harness import CodexAgent

harness = CodexAgent(...)
rollout = MultiTurnRollout(
    sampler,
    template=template,
    env=env,                # the harness needs to start the agent inside the env session
    harness=harness,        # mutually exclusive with tool_manager / followup_fn: the agent program owns its own tools and loop
    max_turns=50,
)
```

After the agent program starts, it is pointed at the `PolicyEndpoint` of this replica; each `step` answers one of its requests, and the next `step` after the program exits returns the trajectory. When the agent rewrites its own history, it opens a new segment; `segment_policy='collect'` treats each segment as an independent training row. See [Rollout](../Components/Rollout/Rollout.md).

## Debugging

- `rollout.stream(trajectory)`: in-process streaming output for display. It produces `StreamDelta` / `StreamToolCall` in real time and ends with `StreamDone`, which gives the transcript; this is not a trainable trajectory.
- `RolloutStatus`: returned by each `step`; contains `turns`, `done`, `stop_reason`, `truncated`, `no_slot`, `policy_version`, and so on.
- `on_episode_end(trajectory, env, episode_id)`: runs before the env session closes, reads the workspace for checks, and returns a dict that is merged into `RolloutStatus.extra`.
