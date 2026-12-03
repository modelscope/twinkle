# Agentic RL Deployment and Training

Agentic RL needs two parts: an execution environment where the model runs its actions, and a GRPO training loop that consumes the resulting trajectories. This page covers the deployment of both and how to connect them, in that order.

The two are orthogonal: switching the execution backend only requires changing the `CODE_RL_BACKEND` environment variable, cross-machine deployment only requires changing one URL, and the training code does not need to change. So validate the full pipeline on a single machine first, then scale out to multiple machines.

The whole page uses [`cookbook/rl/envs/`](https://github.com/modelscope/twinkle/tree/main/cookbook/rl/envs) as the example: a multi-turn code generation task on the MBPP dataset, where the same `train.py` supports two backends. The task, tools, and reward formula are identical; only where the code runs differs, so differences in the experiment curves can be attributed to the execution environment itself.

## Choosing the execution backend

The three options differ mainly in isolation level and its memory cost.

| | OpenEnv embedded | OpenEnv server | AgentENV |
|---|---|---|---|
| Where the env runs | Inside the training process | A standalone HTTP/WebSocket service | A standalone Firecracker microVM |
| Isolation | None | Process / container | microVM (KVM) |
| Executor | Depends on the env package | smolagents AST interpreter | Real CPython |
| Memory per env | KB | KB | **~1GB** |
| Files / pip / subprocesses | Depends on the env package | Not supported | Supported, wiped on destroy |
| Deployment cost | Zero | One `uvicorn` | Requires deploying the server + `/dev/kvm` |

How to choose:

**Pure computation envs** (board games, text games, scoring logic that can be safely evaluated inside the training process): use embedded OpenEnv, zero deployment.

**Needs to run code, but the standard library is enough**: use OpenEnv server mode. It is three orders of magnitude lighter than a microVM; spinning up a virtual machine to run a few lines of `sorted()` is not worth it.

**Needs `unittest` + `@patch`, or the model needs to write files, install packages, or start subprocesses**: AgentENV is the only option. There is a failure mode here that is easy to miss: OpenEnv's `coding_env` is backed by smolagents' `LocalPythonExecutor`, **an AST interpreter, not an OS-level sandbox**. It has no handling for `decorator_list` at all, and **decorators are silently ignored**: `@patch` does not take effect, the test does not fail, and reward produces a well-formed wrong number. This kind of invisible error is harder to locate than a crash. It suits the constraint "only an import whitelist is allowed", and does not suit running adversarial code.

For a full comparison of backend capabilities, see [Execution environments](../Components/Env/Envs.md).

---

# Part 1: Execution environment deployment

## OpenEnv

### Embedded: no deployment needed

The env is instantiated directly inside the training process, with no network hops:

```bash
cd cookbook/rl/multi_turn && python multi_turn_grpo.py
```

When there are many env instances and the CPU becomes the bottleneck, put the envs on a separate CPU `DeviceGroup`, so they do not consume GPU-process memory or the GIL:

```bash
swift rl --tools sandbox --sandbox_kind openenv --sandbox_env_name coding_env \
    --sandbox_num_workers 8 --sandbox_num_envs 64 ...
```

`sandbox_num_envs` is the total session cap across all replicas, and each replica gets `ceil(sandbox_num_envs / sandbox_num_workers)`; with `sandbox_num_workers=1` the envs run locally in the driver, with no RPC.

For `OpenEnvClient` and `AgentEnv` the session / sandbox lifecycle is on the server side, so adding replicas only adds one more RPC hop. Keep a single replica.

### server mode

The env machine does not need a GPU, KVM, or Docker:

```bash
cd cookbook/rl/envs
sh openenv_server/install.sh    # pip install openenv + install coding_env from source
sh openenv_server/serve.sh      # 4 workers x 64 sessions = 256 concurrent sessions
```

`coding_env` is a subpackage inside the OpenEnv repository and is not published to PyPI, so it can only be installed from source: `server_app.py` needs to import `PythonCodeActEnv` and `PyExecutor` from it, and it is also what pulls in smolagents.

The training machine only needs `pip install openenv`, which provides the client class; there is no need to install `coding_env`.

### Why not the upstream server

`serve.sh` starts [`server_app.py` in this directory](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/envs/openenv_server/server_app.py), not the upstream `coding_env.server.app`. Using upstream directly runs into three problems:

```python
class ConcurrentCodeEnv(PythonCodeActEnv):
    # Upstream defaults to False; create_app(max_concurrent_envs > 1) raises
    # ConcurrencyConfigurationError directly, locking the server to a single session
    SUPPORTS_CONCURRENT_SESSIONS = True

    def reset(self, **kwargs):
        # The parent reset() rebuilds the executor and transform with upstream defaults; reconfigure afterwards
        observation = super().reset()
        self._configure()
        return observation

    def _configure(self) -> None:
        # Upstream only authorizes import json; math / collections, common in MBPP, fail outright
        self._executor = PyExecutor(additional_imports=list(ALLOWED_IMPORTS))
        # Upstream's create_safe_coding_transform() overwrites observation.reward with
        # code-style heuristics (-1.0 on open( / import os, +0.1 for short code).
        # This task's reward comes from unit tests; a style score squeezed into the same channel is only noise
        self.transform = None
```

Enabling `SUPPORTS_CONCURRENT_SESSIONS` is safe: `create_app` receives the **class** (used as a factory), each WebSocket connection creates a new instance, and the executor and state are private to each instance.

Also, the HTTP `/step` and `/reset` endpoints do not fit multi-turn scenarios. OpenEnv's two endpoints create a new env for each request and `close()` it right after returning, so state is not kept. Multi-turn episodes must use WebSocket, and `OpenEnvClient` already implements that path.

### Capacity

```
Concurrent session cap = WORKERS x MAX_CONCURRENT_ENVS   # default 4 x 64 = 256
Must be >= BATCH_SIZE x NUM_GENERATIONS                 # default 4 x 8 = 32
```

Connections beyond capacity are rejected by the server, which shows up as a batch of rollouts in which some trajectories have `Error:` for every observation. When you raise `BATCH_SIZE` / `NUM_GENERATIONS`, you must raise `WORKERS` or `MAX_CONCURRENT_ENVS` accordingly.

## AgentENV

[AgentENV](https://github.com/kvcache-ai/AgentENV) uses Firecracker microVMs to provide real operating-system semantics, which suits tool-integrated reasoning and SWE-style tasks.

### Checking the host

All three of the following must hold:

```bash
uname -r                                     # >= 6.8
ls -l /dev/kvm                               # must exist and be readable/writable
modinfo ublk_drv >/dev/null && echo ublk-ok  # the ublk kernel module is required
```

Bare metal usually satisfies them out of the box. Cloud VMs and GPU instances require the cloud vendor to enable nested virtualization, which is off by default in most cases. Managed environments such as containers / K8s Pods / DSW depend on the **host machine**'s kernel and `/dev/kvm`, and also need privileged mode with `/dev` mounted. When the host does not qualify, no software trick inside the container can work around it.

When the conditions are not met, no code change is needed: deploy AgentENV on a separate machine that satisfies them, and point `AENV_API_URL` on the training side at that address. Firecracker **does not support GPU passthrough**, so GPU workloads cannot run inside the sandbox, and the env machine does not need a GPU.

### Installing the server

```bash
cd cookbook/rl/envs
sh agentenv_server/install.sh
```

The script does four things in order: installs the server and the `aenv` CLI, prepares the host through `server --setup-host` (kvm group, ublk module, udev rules, sysctl), prepares the runtime directory, and builds the sandbox template.

Under the hood it calls AgentENV's official `install.sh`, which creates a dedicated non-root `aenv` account (granted only `CAP_NET_ADMIN`/`CAP_SYS_ADMIN` and the kvm group), downloads runtime resources such as Firecracker and the guest kernel, and registers a systemd service. The data directory defaults to `/var/lib/aenv`, where image layers and snapshots are stored; pointing it at a large-capacity disk is recommended:

```bash
curl -fsSL https://raw.githubusercontent.com/kvcache-ai/AgentENV/main/scripts/install.sh \
  | sudo AENV_HOME_PATH=/data/aenv bash
```

When only the client is needed (creating a template on the training machine, or using the Docker deployment):

```bash
curl -fsSL https://raw.githubusercontent.com/kvcache-ai/AgentENV/main/scripts/install-cli.sh | sudo bash
```

### Building the sandbox template

The template is the factory image of the sandbox: dependencies must be preinstalled and baked into the snapshot for the sandbox to reach its startup time of about 50ms. **Dependencies must be preinstalled in the template**; do not run `pip install` at training time. Tens of seconds of install overhead repeated for every trajectory is unacceptable.

`install.sh` has already built the template. To rebuild it by hand:

```bash
sh agentenv_server/install.sh --rebuild    # delete the old template first
```

You can also use the CLI directly:

```bash
aenv auth
# AENV server URL [http://localhost:8000]: http://127.0.0.1:8000
# API key: dummy          # any non-empty string works in a local deployment

aenv build agentenv_server/Dockerfile -t twinkle-code --cpu-count 1 --memory-mb 1024
aenv template watch <template-id>      # wait until ready
```

`aenv build` supports `FROM / RUN / ENV / WORKDIR / USER` (`ENTRYPOINT` is turned into the start command; `EXPOSE / VOLUME / LABEL` are ignored). Pulling the image and converting it to overlaybd both happen on the **server side**, so no docker is needed locally. You only need to rebuild when the Dockerfile changes. To use a ready-made image as is: `aenv pull ubuntu:22.04 --name ubuntu`.

An alias cannot be rebound. If you get `alias 'xxx' already points to ...`, run `aenv template delete xxx` first; `--rebuild` wraps that step.

It is also recommended to preinstall complex tool implementations in the template and keep only a one-line call in the tool handler:

```dockerfile
COPY tools/search.py /opt/tools/search.py
```

That way the tool implementation is version-controlled, distributed with the snapshot, and has zero runtime overhead.

### Starting the service

```bash
sh agentenv_server/serve.sh              # foreground, bound to 127.0.0.1:8000
NOHUP=1 sh agentenv_server/serve.sh      # background, log to /tmp/aenv-server.log
API_ADDR=0.0.0.0:8000 sh agentenv_server/serve.sh   # externally reachable; read the security notes below first
```

The script stops any running instance before starting, so a restart needs no manual kill.

The server's own default listen address is `0.0.0.0:8000`, and the script narrows it to the loopback interface. **AgentENV provides no authentication at all**: if the port is reachable, arbitrary code execution is reachable. When binding `0.0.0.0` you must configure a security-group whitelist.

Verify:

```bash
curl -i http://127.0.0.1:8000/health     # expect 204
```

A single-machine setup does not need AgentENV's gateway / scheduler (both are for multi-node deployment); connecting to the server's `:8000` directly is enough.

### Memory budget

Memory is the main capacity constraint for AgentENV:

```
Concurrent sandboxes = BATCH_SIZE x NUM_GENERATIONS
Memory needed        = concurrent sandboxes x template --memory-mb + 8GB (AgentENV itself + system)
```

At `--memory-mb 1024`, the default 32 concurrent sandboxes need 40GB; the `2 x 4 = 8` concurrency used while validating the pipeline needs only 16GB, so there is no need to buy a large-memory machine up front.

When memory is insufficient, adjust in this order: lower the template's `--memory-mb` (512MB is enough for most tasks) → reduce `batch_size` → rely on auto-sleep (idle sandboxes are paused and their memory is returned to the host).

CPU contention matters too: sandboxes compete with the dataloader/tokenizer for CPU cores, so `ENV_CONCURRENCY` should not exceed the number of idle cores.

## Network and security

twinkle supports two ways to connect: **direct HTTP** when on the same machine or in the same private network/VPC, and **SSH port forwarding** across networks.

The framework does not introduce VPN / NAT-traversal components. Those belong to the network infrastructure layer and are unrelated to the training code. All twinkle sees is a single `http://host:port`.

### Direct HTTP

In an enterprise setting, GPU machines and CPU machines are usually already in the same VPC / IDC / K8s cluster, so no extra network component is needed. `openenv_server/serve.sh` defaults `HOST` to `0.0.0.0` (the script prints a no-authentication warning in that case); you should bind explicitly to the **private network interface**:

```bash
HOST=10.0.1.20 sh openenv_server/serve.sh              # OpenEnv
API_ADDR=10.0.1.20:8000 sh agentenv_server/serve.sh    # AgentENV
```

On the training side only one environment variable changes:

```bash
OPENENV_BASE_URL=http://10.0.1.20:8000 sh run_openenv.sh
AENV_API_URL=http://10.0.1.20:8000     sh run_agentenv.sh
```

The inbound security-group rule should allow only the **training machine's IP/32 or its security group ID**, and open port 8000 only; do not use `0.0.0.0/0`. Confirm the binding took effect with `ss -tlnp | grep 8000`: the output must be `10.0.1.20:8000`, not `0.0.0.0:8000`.

The env service needs keep-alive: once the service goes down, the whole batch of rollouts is wasted. This belongs to operations infrastructure; the existing process manager is enough. A minimal working systemd configuration:

```ini
# /etc/systemd/system/openenv-server.service
[Service]
User=openenv
WorkingDirectory=/opt/twinkle/cookbook/rl/envs/openenv_server
Environment=HOST=10.0.1.20 MAX_CONCURRENT_ENVS=64
ExecStart=/bin/sh serve.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`Restart=always` is the key line: it covers both a process crash and being killed by OOM. Enable it with: `sudo systemctl enable --now openenv-server`.

### SSH port forwarding

Across networks, SSH's role here is not only to establish the connection but also to **add a layer of authentication to a service that has none**: it reuses the existing SSH keys and login auditing, and it is usually an operations channel the enterprise has already approved.

Port forwarding works at the TCP layer and is fully transparent to WebSocket. It has been verified in practice: the handshake, session state across messages, and 8 concurrent sessions sharing one connection all work correctly.

```bash
# Env side: bind to the loopback interface only; unreachable from the network
HOST=127.0.0.1 sh openenv_server/serve.sh

# Training side
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
    -L 8000:127.0.0.1:8000 user@env-host &
OPENENV_BASE_URL=http://127.0.0.1:8000 sh run_openenv.sh
```

`ssh -N` not returning is normal; the blocking state means the tunnel is working. Add `-f` to send it to the background.

Two addresses are easy to confuse: `OPENENV_BASE_URL` takes the **local entry point** `127.0.0.1:8000`, while `127.0.0.1:8000` in `-L` is the target address resolved **from the env machine's point of view**. The same applies to AgentENV, with `AENV_API_URL` changed accordingly.

Long-running jobs must have keep-alive configured: once the forwarding breaks, the whole batch of rollouts is wasted, so do not run it in an interactive shell:

```bash
autossh -M 0 -N -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 8000:127.0.0.1:8000 user@env-host
```

All traffic shares one TCP connection. Each turn transfers only a few KB of code and output; 8 concurrent sessions showed no strain in testing. For hundreds of concurrent sessions, open several forwards and map them to different local ports to spread the load.

### Sandbox egress

Restrict what code inside the sandbox can reach, to prevent model-generated code from scanning the internal network (SSRF) or abusing bandwidth. AgentENV provides a node-level enforced policy in `config/default.toml`, and the defaults are already reasonable:

```toml
[network.egress]
# The sandbox's own egress policy cannot override these
always_denied_cidrs = [
  "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
  "169.254.0.0/16",              # <- key: blocks the cloud metadata service 169.254.169.254
  "172.16.0.0/12", "192.168.0.0/16",
]
```

`169.254.0.0/16` is the most important entry: it blocks the cloud vendor's metadata service, preventing code in the sandbox from stealing IAM temporary credentials and thereby gaining access to the whole cloud account. Standard-library algorithm tasks need no network access, so use the defaults as they are.

When you need to relax the policy, pass one in at sandbox granularity:

```python
# base_policy: Default | Allow | Deny
{'base_policy': 'Deny',
 'egress': {'allowed_domains': ['pypi.org', 'files.pythonhosted.org'],
            'denied_cidrs': ['10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16']}}
```

One last point bears emphasis: the API key used by `aenv auth` **does not authenticate anything**. In a local deployment any non-empty string passes, and there is no tenant isolation either: anyone with a sandbox-id can read, write to, and destroy that sandbox, and `GET /sandboxes` lists all sandboxes. When exposing the service externally, you must build your own authentication/tenant/quota layer, keep AgentENV inside a private network, and expose only your own higher-level API.


---

# Part 2: Training integration

This part continues with `cookbook/rl/envs/` as the example. Code generation was chosen as the task for two reasons: its reward can be computed objectively by unit tests, with no judge model; and the multi-turn interaction has inherent semantics: write, try, fix, submit.

## The action space visible to the model

Only two tools are exposed to the model (defined in `_openenv.py` / `_agentenv.py`): `run_python(code)` runs code in the environment, and `submit_solution(code)` submits the final answer.

The second tool deserves its own explanation. It is **not sent to the server**:

```python
def _submit_solution(sandbox, arguments: Dict[str, Any]) -> str:
    code = (arguments.get('code') or '').strip()
    if not code:
        return "Error: 'code' argument is required."
    sandbox.submitted_code = code
    return 'Solution submitted.'
```

The tool is registered as a local handler through `register_tool`. It does not run any command inside the sandbox; it only records the source code on that episode's sandbox object for scoring. This is a general pattern: **the model's actions and the bookkeeping the training needs are two separate layers**. The latter belongs in a local handler and should not pollute the environment protocol.

The system prompt must describe the backend semantics accurately, or the model will write code based on a wrong mental model. The two backends are exactly **opposite** on this point:

- OpenEnv session: `The interpreter keeps its state between calls`: a function defined in one turn can be called directly in the next. Also list the whitelist of available modules, and state that there is no file/network access.
- AgentENV: `Each call runs in a FRESH process, so every snippet must be self-contained`.

On the AgentENV side, the built-in `run_command` / `read_file` / `write_file` are also turned off through `include_default_tools=False`, so that the action space aligns exactly with the task and reward attribution stays clean.

The tool set is a client-side concept. The AgentENV server itself **does not define tools**; it only provides capability primitives: arbitrary command execution, file read/write, and port proxying. Besides `register_tool(schema, handler)`, it also provides `register_command_tool`, a command-template variant:

```python
env.register_command_tool(
    {'type': 'function', 'function': {
        'name': 'run_tests',
        'description': '运行任务测试集。',
        'parameters': {'type': 'object',
                       'properties': {'test_file': {'type': 'string'}},
                       'required': ['test_file']}}},
    'cd /workspace && pytest {test_file} -x -q')     # formatted with the tool arguments
```

The handler signature is `handler(sandbox, arguments) -> str`, and the return value is the observation. `sandbox` is the episode's `AgentSandbox`; inside the handler you can use `sandbox.run_command(...)` and `sandbox.sandbox` (the raw E2B handle, which gives access to the PTY, file watch, and similar capabilities). Registering under an existing name overrides the built-in tool.

## One-to-one mapping between trajectories and env sessions

The env instance is handed to the rollout through `env=`, and the `Env` base class opens a separate session for each trajectory by `episode_id`: `OpenEnvClient` creates one WebSocket session per episode on the server, and `AgentEnv` starts one sandbox per episode. Inside the rollout, `EnvTool.from_env(env, episode_id, tool_infos)` binds the environment tools to that session, and together with the shared `tool_manager` they form the episode's tool set:

```python
env = backend.make_env()          # one client instance is enough; sessions are isolated per episode
rollout = MultiTurnRollout(
    sampler=sampler,
    template=rollout_template,
    sampling_params=sampling_params,
    max_turns=MAX_TURNS,
    env=env,
    on_episode_end=score_episode,  # score before the session closes; see the next section
)

all_trajectories = rollout(expand_prompts)
```

The session opens when the episode starts and closes when it ends; the driver does not need to manage an env list by hand. Scoring logic that needs to read the environment's workspace goes in `on_episode_end(trajectory, env, episode_id)`: it runs before the session closes, and the dict it returns is merged into `RolloutStatus.extra` and returned with the trajectory.

There is another behavior that is easy to miss: the termination condition of `MultiTurnRollout` is **the model no longer issuing tool calls** (or reaching `MAX_TURNS` / the length limit). It **does not read** `EnvTool.done`. So the system prompt must explicitly require "do not call any tool after submitting", or the turn keeps running until `MAX_TURNS`.

## Reward: unit tests, not a judge model

Each MBPP sample comes with several `assert`s. Before the episode's session closes (in `on_episode_end`), the hidden tests are replayed. For the two backends, **the shape of the script is decided by backend capability, while the reward formula is identical**.

On the AgentENV side it is real CPython, so a plain script is generated directly: each assertion is wrapped in `try`, and at the end it prints `TESTS_PASSED n total`.

On the OpenEnv side they are executed one by one in the **same session**, and `assert X` is rewritten to `print(X)`. The purpose is diagnosability: the exception thrown by a failing `assert` cannot be told apart from a crash inside the solution. Switching to print separates "the assertion evaluated to False" from "the code crashed", and an exception from one test does not stop the remaining tests from running. The executor itself supports `assert` / `try`; this is not a workaround for a missing capability.

The OpenEnv side uses `env.execute()` rather than `env.step()`: `execute()` returns the server's **raw** `StepResult`, from which structured fields such as `exit_code` can be read; `step()` returns the text rendered for the model and counts toward the episode. Scoring logic should not appear in the model's conversation.

Reward shaping:

```python
rate = passed / total if total else 0.0
if total and passed == total:
    return 1.0, rate                    # all correct
if getattr(sandbox, 'submitted_code', None):
    return 0.1 + 0.4 * rate, rate       # submitted, partially correct -> 0.1 ~ 0.5
return 0.0, rate                        # not submitted
```

The shape guarantees "all correct > partially correct > submitted but all wrong > not submitted", and the 1.0 for all-correct is clearly higher than the 0.5 ceiling for partially correct. Otherwise the model learns to submit a fake implementation that "barely passes the first test".

**Giving 0.1 base score for the submit action itself** is deliberate: early in training every trajectory has reward 0, so GRPO's within-group advantages are all 0 and no useful learning signal can be produced. The base score provides the first gradient signal.

The sandbox itself produces no reward; scoring is done uniformly in `on_episode_end` or in the training loop. If you need to score inside the sandbox, have the tool output a structured result and parse it on the driver side.

## Within-group layout for GRPO

```python
batch = [dataset[(sample_cursor + i) % len(dataset)] for i in range(BATCH_SIZE)]
expanded = [s for s in batch for _ in range(NUM_GENERATIONS)]   # N consecutive copies of the same problem
...
advantages = advantage_fn(total_rewards, num_generations=NUM_GENERATIONS, scale='group').tolist()
```

Note how `expanded` is written: `for s in batch for _ in range(N)` places the N rollouts of the same problem **contiguously** in the list, and `GRPOAdvantage` splits groups by that layout. Writing `for _ in range(N) for s in batch` misaligns the groups entirely: the training run looks normal on the surface but actually learns nothing useful.

## Starting training

The training hyperparameters are constants at the top of `train.py` (`BATCH_SIZE`, `NUM_GENERATIONS`, `MAX_STEPS`, `MODEL_GPUS`, etc.), shared by both backends. `run_*.sh` only selects the backend and forwards the connection-related environment variables; it does not accept training arguments. Validate the full pipeline at low concurrency first, to save time and compute: change `train.py` to `BATCH_SIZE = 2`, `NUM_GENERATIONS = 4`, `MAX_STEPS = 2`, then:

```bash
cd cookbook/rl/envs

# OpenEnv
sh run_openenv.sh

# AgentENV
sh run_agentenv.sh
```

But do not set the concurrency too low: the number of trajectories (`BATCH_SIZE x NUM_GENERATIONS`) must be ≥ `MODEL_GPUS` (default 4). Otherwise too few remain after length filtering, the whole batch is skipped, and the log just repeats `skipping this batch`. That behavior looks like a hang rather than an error, and is harder to locate than an explicit crash. The `2 x 4 = 8` above leaves a 2x margin.

To scale up to real training: change to `BATCH_SIZE = 8`, `NUM_GENERATIONS = 16`, `MAX_STEPS = 500`, and specify the connection address and concurrency through environment variables:

```bash
OPENENV_BASE_URL=http://10.0.0.5:8000 MAX_TURNS=8 ENV_CONCURRENCY=32 \
sh run_openenv.sh
```

Environment variables you can override:

| Variable | Default | Description |
|---|---|---|
| `MAX_TURNS` | `6` | Maximum number of tool-call turns per episode |
| `ENV_CONCURRENCY` | `16` | Number of driver threads for concurrent creation / destruction / scoring |
| `OPENENV_BASE_URL` | `http://127.0.0.1:8000` | OpenEnv service address (can also be a load balancer) |
| `OPENENV_ENV_NAME` | `coding_env` | Env package name; decides the client + Action classes |
| `OPENENV_MESSAGE_TIMEOUT_S` | `120` | Per-message timeout |
| `AENV_API_URL` | `http://127.0.0.1:8000` | AgentENV address |
| `AENV_TEMPLATE` | `twinkle-code` | Template name |
| `SANDBOX_TIMEOUT` | `600` | Sandbox idle timeout (seconds) |
| `AENV_COMMAND_TIMEOUT` | `60` | Per-command timeout inside the sandbox (seconds) |

Both backends share the same `train.py` training constants, so the hyperparameters are consistent by construction, and changes in reward can be attributed to the execution backend rather than to hyperparameter differences.

`AENV_API_URL` cannot be replaced by `E2B_API_URL`: setting only the latter silently falls back to the default value.

## Monitoring metrics

The log prints one line per step:

```
[Step 0] {'train/code_acc': 0.031, 'train/test_pass_rate': 0.208, 'train/avg_reward': 0.145, ...}
```

Task metrics:

| Metric | Meaning and interpretation |
|---|---|
| `train/code_acc` | pass@1, the fraction of samples that pass all hidden tests. This is the metric that actually needs to go up |
| `train/test_pass_rate` | Average unit-test pass rate. Smoother than `code_acc`; watch its change first early on |
| `train/avg_reward` | Mean of the shaped reward. If it rises while `code_acc` does not, the model is gaming the 0.1 submit base score |
| `train/avg_turns` | Average number of turns. Hugging `MAX_TURNS` means the model often uses up its turns without submitting |
| `train/max_turns` / `train/min_turns` | Turn distribution within the batch. `max_turns` hitting the cap means some trajectories were truncated; `min_turns` close to 1 means trajectories often submit or give up on the first turn |

Policy health (registered through `model.add_metric('GRPOMetric', ...)`):

| Metric | Meaning and interpretation |
|---|---|
| `train/approx_kl` | KL between the new and old policies (Schulman K3 estimator). A sudden spike is a precursor of policy collapse |
| `train/clip_ratio` | Fraction of PPO clipping triggered (with `_low` / `_high` breakdowns). Staying high for a long time means each update step is too aggressive |
| `train/token_kl_max` / `train/token_ratio_max` | Per-token extremes of KL / probability ratio, used to locate a collapse |
| `train/policy_confidence` | `exp(mean_logp)`, the average confidence of the policy |

The `epsilon` of `GRPOMetric` must match `set_loss('GRPOLoss', epsilon=...)`, or the clipping threshold counted by `clip_ratio` is not the one actually in effect. `train/entropy` only appears with `GRPOLoss(entropy_coef > 0)`, but that option adds an entropy bonus to the loss and **thereby changes the training objective**, so do not enable it just to observe the metric.

## Migrating to a custom task

When reusing this scaffold you usually only need to change four places; the training loop, GRPO configuration, weight sync, and metrics need no change:

1. **Dataset**: replace `load_mbpp()` with a custom loading function that produces `{'prompt', ...fields needed for scoring}`.
2. **Tools**: `TOOL_SCHEMA` and the handlers. Server-side capabilities go through the default action path; client-side bookkeeping uses `register_tool`.
3. **Reward**: `score()` inside `extract_rewards()`. Prefer signals that can be computed objectively (unit tests, exact match, executable checks); consider a judge model only when no such signal is available.
4. **System prompt**: must describe the backend semantics accurately (whether state is kept across turns, which modules and permissions exist, the turn budget).

To add a backend: write `_xxx.py` (providing `NAME`, `SYSTEM_PROMPT`, `TOOL_SCHEMA`, `make_env()`, `run_tests()`, `describe()`) and `run_xxx.sh`, then add the name to `BACKENDS` in `train.py`.

---

# Troubleshooting

## Pre-launch checklist

- [ ] The service is **not** bound to `0.0.0.0` (confirm with `ss -tlnp | grep 8000`)
- [ ] Direct private-network connection: the inbound security-group rule allows only the training machine, not `0.0.0.0/0`
- [ ] Cross-network: the env side binds `127.0.0.1` and is accessed only through SSH port forwarding
- [ ] Capacity ≥ `BATCH_SIZE x NUM_GENERATIONS` (for AgentENV, also check memory)
- [ ] The env service has keep-alive configured (systemd), the SSH forward has keep-alive configured (autossh), and neither is running in an interactive shell
- [ ] The full pipeline has been verified with `BATCH_SIZE=2`, `NUM_GENERATIONS=4`, `MAX_STEPS=2`
- [ ] AgentENV's `always_denied_cidrs` has not been relaxed just to "get the sandbox connected"

## Env side

| Symptom | Cause and fix |
|---|---|
| Some trajectories in a batch have `Error:` for every observation | Server capacity is insufficient. Check `WORKERS x MAX_CONCURRENT_ENVS ≥ BATCH_SIZE x NUM_GENERATIONS` |
| The model reports that `import math` is not allowed | The `ALLOWED_IMPORTS` whitelist is not in effect; confirm `_configure()` is called again after `reset()` |
| `ConcurrencyConfigurationError` | The upstream `coding_env.server.app` was started (single session). Use `openenv_server/server_app.py` instead |
| Odd values like ±0.1 / -1.0 mixed into the reward | The env's reward transform was not disabled; check `self.transform = None` |
| Timeout / message-wait error | Raise `OPENENV_MESSAGE_TIMEOUT_S`. The executor itself has three more limits: 30s wall-clock per execution, 10 million operations, and 1 million while iterations, so the value only matters if it stays above 30s |
| `Address already in use` | The port is occupied. Run `ss -tlnp \| grep 8000` to find the occupying process, or switch to `PORT=8001` |

## AgentENV side

| Symptom | Cause and fix |
|---|---|
| `/dev/kvm is not accessible` | The running account is not in the kvm group, or the host has no KVM. Run `sudo server --setup-host --runtime-user aenv --runtime-group aenv` and restart |
| `ublk_drv is not loaded` | Run `sudo modprobe ublk_drv`; kernels < 6.8 need an upgrade |
| `ImportError: AgentEnv requires the E2B SDK` | `pip install 'e2b>=2.7'` |
| `Invalid API key format: expected "e2b_"` | A client-side local check in the old e2b SDK before it sends the request. Upgrade to `e2b>=2.7`: the check has been removed, and the `validate_api_key=False` passed by `AgentEnv` is ignored |
| `400: template xxx not found` | The template was not created, or the build has not reached ready. Check the status with `aenv template list` |
| `alias 'xxx' already points to ...` | An alias cannot be rebound; run `aenv template delete xxx` first |
| `pip install` fails inside the sandbox | Egress is blocked by policy, or PyPI is unreachable from the current network; preinstall in the template instead |
| Sandbox reported unavailable mid-trajectory | `SANDBOX_TIMEOUT` is shorter than the trajectory duration, so the sandbox was auto-paused. Raise it |
| Batch startup is slow | Raise `ENV_CONCURRENCY`; confirm dependencies are preinstalled in the template rather than installed at runtime |
| Dependencies are re-downloaded on every restart | `AENV_HOME_PATH` is not set, so it lands in `/tmp/aenv-test-<uid>/` (the test default of `run-with-capabilities.sh`) and gets cleaned up by `/tmp`. `serve.sh` pins it to `/var/lib/aenv` |
| `load config ... Permission denied` | A binary compiled from source hard-codes the compile-time path as the default config location, and after dropping privileges to `aenv` it cannot read `/root`. Point `AENV_CONFIG_PATH` at a copy `aenv` can read; `serve.sh` already handles this |

## Training side

| Symptom | Cause and fix |
|---|---|
| Skipped because too few valid trajectories | Most trajectories were filtered for being too long. Lower `MAX_TURNS` / `MAX_NEW_TOKENS`, or trim the tool output (on the AgentENV side observations are truncated to 32K characters by default); also confirm the number of trajectories is ≥ `MODEL_GPUS` |
| Reward stays at 0 | First run `run_tests` alone to score a known-correct solution, and confirm the scoring path itself works, then investigate the model |
| Training constants do not take effect | `BATCH_SIZE` and the like are constants at the top of `train.py` and must be changed in the file directly; `run_*.sh` only forwards environment variables |

---

# Appendix: deployment workarounds for restricted networks

This section is only needed when the **default path is unavailable**, in environments that cannot reach public sources such as Docker Hub, GitHub, and PyPI (isolated enterprise networks, private clusters, or regions with egress restrictions). If `install.sh` already succeeded and the template is built, skip this section.

The image addresses and package sources below are examples; replace them with the internal mirrors actually reachable in your environment.

## Image sources

The default Dockerfile depends on the external network in two places: `FROM python:3.11-slim` and `RUN pip install`. They need to be handled separately.

**Base image**: the server only searches `[image.resolver] search_registries`, which defaults to `docker.io` / `ghcr.io`. When both are unreachable, the typical errors are `dial tcp ...: i/o timeout` (timeout) or 401 (authentication required). Writing the fully qualified name bypasses the search list, and **`library/` cannot be omitted** (the real path of the official image on Hub is `library/python`):

```bash
BASE_IMAGE=<your-registry>/library/python:3.11-slim sh agentenv_server/install.sh
```

`BASE_IMAGE` is passed to `aenv build --image`, overriding `FROM` in the Dockerfile, so the file needs no change.

Probe the reachability of candidate mirrors first, to avoid a wasted build. Both 200 and 401 count as reachable (401 means a token must be fetched first, which is normal); a timeout means unavailable:

```bash
for R in <registry-1> <registry-2>; do
    printf "%-24s " "$R"
    timeout 15 curl -s -o /dev/null -w '%{http_code}\n' \
        "https://$R/v2/library/python/manifests/3.11-slim"
done
```

A status code alone is not enough to prove the mirror works: some proxies complete the TLS handshake but cannot fetch the full manifest. To confirm, compare the response body size: a real multi-arch index is several KB, while an error page is usually under 200 bytes.

Public proxy sites can stop working or be rate-limited at any time, so they are not suitable for long-term training. For production, mirror the images into your own container registry (Harbor, or a managed registry from your cloud vendor) placed in the same private network as the env machine.

**pip**: if pypi.org is unreachable inside the sandbox, set `ENV PIP_INDEX_URL` in the Dockerfile (the default Dockerfile does not include this line; add it yourself), and it must come **before** `RUN pip install`.

When a build fails, use `aenv template watch <id>` to see why. Two common causes:

- `all registry candidates failed during manifest fetch`: the base image cannot be pulled; switch it as described above.
- `overlaybd-commit ... failed to perform commit(), 2: No such file or directory`: the image was pulled but the conversion failed. First confirm `FROM` points at the right image (large images of tens of GB and hundreds of layers tend to get stuck here); once confirmed, check that overlaybd is fully installed: `/var/lib/aenv/deps/overlaybd/bin/` should contain four binaries (create / apply / commit / resize), and `/etc/overlaybd/overlaybd.json` should exist.

`open /root/.regctl/config.json: permission denied` in the log is only a WARN (the server tries to read root's home after dropping to `aenv`); pulling public images is not affected. But when configuring private registry credentials, first give it a writable HOME:

```bash
sudo install -d -o aenv -g aenv /var/lib/aenv/home
```

## When install.sh fails to download: build from source

`install.sh` depends on only two external endpoints: `api.github.com` for release metadata, then `github.com/.../releases/download/` to download two assets (`aenv-linux-x86_64`, 9.3MB, and `aenv-server-linux-x86_64.tar.gz`, 68MB). The latter redirects with a 302 to `release-assets.githubusercontent.com`, which in some network environments is easily reset mid-transfer (`curl: (56) Recv failure` or `(92)`).

Try a proxy first: `export https_proxy=...` and rerun. `install.sh` uses curl throughout and honors env proxies. Only without a proxy do you need this section's approach.

One thing must be clear up front: **compilation only solves the Rust binary part.** Besides `server`, the prebuilt tarball also contains a `deps/` directory (firecracker, guest kernel, tools driver, overlaybd, regctl). Those are not build outputs and must be prepared separately. This is the step where this approach is most likely to run into trouble.

### Prerequisites

If `static.rust-lang.org` / `crates.io` are not directly reachable, configure a working crates mirror (below, `<rust-mirror>` / `<crates-mirror>` are placeholders; replace them with addresses reachable in your environment). **Set the variables before installing rustup**; in the wrong order you have to redo it:

```bash
# Write into the profile: AgentENV has a rust-toolchain.toml, and the first cargo build pulls the toolchain again
cat >> ~/.bashrc <<'EOF'
export RUSTUP_DIST_SERVER=<rust-mirror>
export RUSTUP_UPDATE_ROOT=<rust-mirror>/rustup
EOF
. ~/.bashrc

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"

# Most mirrors only support the sparse index, which needs cargo >= 1.68. Overwrite the file: two >> in a row
# produce a duplicate [source.crates-io] and the TOML fails to parse
tee "${CARGO_HOME:-$HOME/.cargo}/config.toml" >/dev/null <<'EOF'
[source.crates-io]
replace-with = 'mirror'

[source.mirror]
registry = "sparse+<crates-mirror>/"

[net]
retry = 5

[http]
timeout = 60
EOF

sudo apt-get update      # upgrade does not refresh the index; skipping this fails with Unable to locate package

# Build dependencies (same as the builder stage of Dockerfile.agentenv). clang / libclang-dev are
# required by uvm-ublk-daemon: it generates the ublk kernel bindings with bindgen and fails with Unable to find libclang without them
sudo apt-get install -y build-essential pkg-config libssl-dev \
     clang libclang-dev libprotobuf-dev protobuf-compiler

# Runtime dependencies (same as the runtime-base stage). libaio1t64 is the Ubuntu 24.04 package name;
# on 22.04 / Debian 12 it is called libaio1
sudo apt-get install -y ca-certificates curl dpkg e2fsprogs iproute2 iptables \
     jq libaio1t64 sudo umoci zstd
```

`protobuf-compiler` must come from the system package: `make ci-deps-protoc` downloads protoc from GitHub Releases, which is exactly the unreachable path. On Debian 13+, `pkg-config` has been renamed to `pkgconf`.

Whether the mirror takes effect can be seen on the first line of `cargo build`, which must be ``Updating `mirror` index``. If it still says `Updating crates.io index`, `config.toml` was not read. The usual causes are `CARGO_HOME` pointing elsewhere, or `~/.cargo` not existing yet when the file was written. Note that `an/yh/anyhow` in the error is a sparse path, but cargo >= 1.70 uses sparse by default, so **this is not evidence that the mirror is in effect**.

### Build and install

```bash
git clone https://github.com/kvcache-ai/AgentENV.git && cd AgentENV
cargo build --release -p agentenv --bin server
cargo build --release -p aenv
cargo build --release -p uvm-ublk -p uvm-ublk-daemon

sudo install -m 0755 target/release/aenv   /usr/local/bin/aenv
sudo install -m 0755 target/release/server /usr/local/bin/server
sudo install -D -m 0755 target/release/uvm-ublk-daemon /var/lib/aenv/ublk/uvm-ublk-daemon
sudo install -D -m 0640 config/default.toml /var/lib/aenv/config/config.toml

sudo groupadd --system aenv
sudo useradd --system --gid aenv --home-dir /var/lib/aenv \
     --no-create-home --shell /usr/sbin/nologin aenv
```

The location of that last `config.toml` matters especially: **a binary compiled from source hard-codes the compile-time repository path as the default config location** (`CARGO_MANIFEST_DIR` in `cfg.rs`). If you build in `/root/AgentENV`, it looks for `/root/AgentENV/config/default.toml`, and after dropping privileges to `aenv` it has no access to `/root` (0700), hence `Permission denied`. So put a copy of the config somewhere `aenv` can read, and point `AENV_CONFIG_PATH` at that copy at startup. `agentenv_server/serve.sh` already handles this.

### Preparing deps

```bash
E="AENV_CONFIG_PATH=/var/lib/aenv/config/config.toml AENV_HOME_PATH=/var/lib/aenv"
sudo env $E /usr/local/bin/server --setup-only
```

When the download fails, first confirm where each file comes from. The following five URLs are everything it needs to download (defined in `config/deps_manifest.toml`):

```
firecracker + cpu-template-helper  https://pub-4ee15c400f554ab7a9eac3f5bc8f53de.r2.dev/firecracker-1.15.1-patch-v1-x86_64.tgz
guest kernel                      https://pub-4ee15c400f554ab7a9eac3f5bc8f53de.r2.dev/vmlinux-6.1.175
regctl                            https://github.com/regclient/regclient/releases/download/v0.11.5/regctl-linux-amd64
overlaybd .deb                    https://github.com/containerd/overlaybd/releases/download/v1.0.18/overlaybd-1.0.18-20260710.cee2186.{target}.deb
tools.ext4                        ghcr.io/zlzgithub-0801/agentenv-tools:0.1.0   (OCI image; export it with regctl/docker)
```

Do not hard-code `{target}`: `overlaybd.rs` reads `/etc/os-release` and replaces it automatically with `ubuntu1.<version>.<arch>`. The only part you need to copy verbatim is the date plus git hash segment `1.0.18-20260710.cee2186`.

Download the failed resources on a machine with internet access, then **place the files in advance**: `download_file` skips the download if the target file already exists and is non-empty. The target path is the `dest=` in the failure log:

```bash
# Log: downloading url="https://pub-...r2.dev/firecracker-1.15.1-patch-v1-x86_64.tgz"
#                    dest=/var/lib/aenv/deps/firecracker/1.15.1-patch-v1/firecracker-1.15.1-patch-v1-x86_64.tgz
# scp to the dest= path (identical file name), then:
sudo chown -R aenv:aenv /var/lib/aenv/deps
sudo env $E /usr/local/bin/server --setup-only
```

This method works for all five dependencies, with no config change. overlaybd has no local-path switch, but the method applies anyway: put the `.deb` in `/var/lib/aenv/deps/overlaybd/downloads/` (file name taken from the last URL segment, with `{target}` already replaced), and `package_url` will not be accessed.

You can also edit `/var/lib/aenv/config/config.toml` to point at the directory holding the files. Note that the `[firecracker]`, `[kernel]`, and `[tools]` **sections already exist**; add the keys inside them and **do not append sections with the same name**: duplicate tables in TOML fail to parse outright:

```toml
[firecracker]                                      # existing section; keep boot_args and the rest as is
binary_path = "/opt/aenv-assets/firecracker"       # the binary unpacked from the tgz, not the tgz
[kernel]                                           # existing section (empty)
image_path = "/opt/aenv-assets/vmlinux.bin"
[tools]                                            # existing section; keep control_plane_port as is
version = "0.1.0"                                  # must be paired with drive_path
drive_path = "/opt/aenv-assets/tools.ext4"
```

You must create `/opt/aenv-assets` yourself; it is not an existing directory.

### Starting the service

```bash
sudo env $E /usr/local/bin/server --setup-host --runtime-user aenv --runtime-group aenv
sudo chown -R aenv:aenv /var/lib/aenv
sh cookbook/rl/envs/agentenv_server/serve.sh
```

Several environment variables in `serve.sh` cannot be omitted: `AENV_RUN_USER=aenv` (if unset, it falls back through three layers, `SUDO_USER` → repository owner → `aenv`; running directly as root gives unstable results), `AENV_HOME_PATH=/var/lib/aenv` (if unset, it lands in `/tmp/aenv-test-<uid>/`, and after cleanup several hundred MB must be downloaded again), and `AENV_CONFIG_PATH` (the compile-path issue described above).

Note that the change that adds `aenv` to the kvm group in `--setup-host` does not take effect in existing sessions; it relies on `--init-groups` of `run-with-capabilities.sh` to reinitialize. Bypassing it and starting the server directly fails because kvm permissions cannot be obtained.

> The build-from-source path has not been tested end to end; the reachability of deps downloads varies by machine.

## Docker deployment

```bash
curl -fsSL https://raw.githubusercontent.com/kvcache-ai/AgentENV/main/scripts/docker-setup.sh | sudo bash
docker run -d --privileged -v /dev:/dev -p 8000:8000 ghcr.io/kvcache-ai/aenv-server:latest
```

Here Docker is only the **deployment vehicle**; the sandbox is still a Firecracker microVM and likewise needs the host's KVM. The image pull from `ghcr.io` is also distributed through GitHub, and may be equally unreachable on a restricted network.

---

## Related docs

- Component reference: [Execution environments](../Components/Env/Envs.md) (`Env` abstraction, `EnvTool`, the two OpenEnv modes, `AgentEnv`)
- Multi-turn tool calls: [Multi-Turn Tool Usage](./Multi-Turn-Tool-Usage.md)
- Runnable examples: `cookbook/rl/envs/` (code task, two backends), `cookbook/rl/multi_turn/` (embedded OpenEnv)
- Upstream OpenEnv repository: <https://github.com/meta-pytorch/OpenEnv>
- Official AgentENV documentation: <https://kvcache-ai.github.io/AgentENV/>
