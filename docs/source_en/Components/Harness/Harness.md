# Harness

Harness lets an external CLI agent program (codex, ms-agent, etc.) drive an episode: the program is launched inside the episode's `Env` session, each of its model requests is answered by the training policy, and the rollout records these requests and replies as a trainable trajectory. `MultiTurnRollout(harness=...)` takes this path.

## CliAgent base class

`CliAgent` only describes "how to run an agent program on one task" and has nothing to do with training:

```python
from twinkle_agentic.harness import CliAgent

class CliAgent(ABC):
    protocol: Literal['chat', 'responses'] = 'chat'   # the OpenAI protocol the program speaks
    timeout: float = 1800.0                           # seconds before the program is terminated

    def task(self, trajectory) -> str: ...            # task text handed to the agent
    def echo_fold(self, text: str) -> str: ...         # how the history echoed back by the agent is joined on a continuation turn
    def noise_reply(self, messages, tools, params) -> Optional[Dict]: ...
    @abstractmethod
    def command(self, *, task: str, base_url: str, api_key: str, workspace: str) -> str: ...
```

- `protocol`: `'chat'` maps to `/v1/chat/completions` and `'responses'` maps to `/v1/responses`. The rollout mounts the matching `PolicyEndpoint` on this replica accordingly.
- `timeout`: the episode has no other upper bound; the agent decides when to end. The program must exit once it is done, and its exit ends the episode.
- `task(trajectory)`: the task text handed to the agent. The default `default_task_text` joins all system and user messages in the trajectory, in order, into one string. The agent program brings its own system prompt, and passing only the last user message would drop the framing written by the caller.
- `echo_fold(text)`: a chat-protocol agent sends the fragments of one length-continuation back as a single assistant message. The default joins them as-is per protocol; an agent that rewrites each stored message before sending (ms-agent strips leading and trailing whitespace) must override this with the same rewrite, so that the rollout can fold the fragments into the same string the agent sees and recognize a continuation turn as a continuation rather than as a rewritten piece of history.
- `noise_reply(messages, tools, params)`: for requests the program sends that should not be treated as generation training (heartbeats, handshakes, probes expecting a specific shape), a subclass returns the complete reply dict here (`message` / `finish_reason` / `usage`), which is sent back to the program as-is; returning `None` handles it as generation. Such replies are masked out, keeping only the conversation prefix, and consume no sampling.
- `command(task, base_url, api_key, workspace)`: returns a shell command that the rollout executes inside the episode's env session via `env.run_script(episode_id, command, 'shell', timeout)`.
  - `base_url`: the OpenAI-compatible endpoint serving the training policy. It must be the address the agent actually calls, otherwise a different model is being trained.
  - `api_key`: both the API key and the identity of this episode; the agent must keep sending this key no matter how it manages the conversation, otherwise requests do not land on any episode.
  - `workspace`: the working directory; `''` when the env does not maintain a workspace.

## Built-in agents

### CodexAgent

Runs `codex exec` over the Responses protocol. The policy is declared as a custom model provider (`model_providers.twinkle`), `base_url` points at the training endpoint, and the key is read from `TWINKLE_API_KEY`; the user config in the image or `OPENAI_*` environment variables cannot point the episode at another model. Sandbox and approvals are off: the env session is the sandbox.

```python
from twinkle_agentic.harness import CodexAgent

harness = CodexAgent(
    model='twinkle-policy',     # model name sent with every request; the endpoint ignores it
    install='npm i -g @openai/codex',   # shell command run before the agent, joined with &&; omit if the image already has it
    extra_args='',              # appended verbatim to the end of codex exec, before the task
    timeout=1800,
)
```

### MsAgent

Runs `ms-agent run` over the chat protocol. The endpoint and key are injected through `OPENAI_BASE_URL` / `OPENAI_API_KEY`; ms-agent overrides config leaf nodes with environment variables of the same name, so the config must declare the two leaves `llm.openai_base_url` and `llm.openai_api_key` (the values may be empty) for the injection to take effect and override the hard-coded values in the yaml. A config without these two leaves falls back to ms-agent's default server endpoint (api.openai.com); the environment variables alone do not create keys. `MsAgent` validates the actually loaded config inside the episode environment: it raises `ValueError` if `llm.service` is not openai, if the endpoint or key is not bound to this episode, or if there is neither an `llm` node nor a workflow config. It applies `strip()` to each stored message before sending, and `echo_fold` is overridden with the same rule.

```python
from twinkle_agentic.harness import MsAgent

harness = MsAgent(
    config=None,                # --config: config directory or repo id; set service: openai and the model name here
    output_dir='ms_agent_runs',  # one subdirectory per episode named after the key; relative paths are relative to workspace
    install=None,
    trust_remote_code=False,     # required by configs that load custom callbacks or tools
    extra_args='',
    timeout=1800,
)
```

## Use in a rollout

```python
from twinkle_agentic.rollout import MultiTurnRollout

rollout = MultiTurnRollout(
    sampler,
    template=template,
    env=env,             # the harness needs to launch the agent inside the env session
    harness=harness,      # mutually exclusive with tool_manager / followup_fn: the agent program owns its own tools and loop
    max_turns=50,         # one step per agent request
)
```

The first `step` runs `command` inside the episode's env session, and each subsequent `step` answers one request from the program; the next `step` after the program exits returns the trajectory. The prompt sent by the program is taken at the token level: when it only extends what has already been recorded, only the new part is encoded; when the program rewrites history, a new segment is opened, and `segment_policy='collect'` treats each segment as an independent training row.

## Custom agents

Subclass `CliAgent` and implement `command`; override `noise_reply` when the agent has fixed-format handshake or probe traffic, and `echo_fold` when it has custom message rewriting:

```python
from twinkle_agentic.harness import CliAgent

class MyAgent(CliAgent):
    protocol = 'chat'

    def command(self, *, task, base_url, api_key, workspace):
        return (f'cd {workspace} && OPENAI_BASE_URL={base_url} OPENAI_API_KEY={api_key} '
                f'my-agent run --task {task!r}')
```

`PolicyEndpoint` is an OpenAI-protocol server in front of the rollout, one per rollout replica, started on first use; `ChatEndpoint` and `ResponsesEndpoint` implement the two protocols and are selected by `protocol`. Agent requests are attributed to an episode's queue by their API key, not by matching conversation content: two episodes of the same task start with identical messages, and prefix matching would hand one episode's tokens to another.
