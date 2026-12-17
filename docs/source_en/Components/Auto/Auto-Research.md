# Auto-Research

Twinkle Auto is a terminal-based intelligent training assistant that lets you **control, monitor, and debug ML training in natural language**. It combines a chat-driven AI agent with an automated health monitor that can detect and fix training failures on its own.

## Architecture overview

```
┌──────────────────────────────────────────────────────────┐
│ TwinkleAuto (asyncio chat loop)                           │
│                                                          │
│ Core components:                                          │
│   AgentLoop  ─── LLM tool-calling loop                   │
│   TrainingMonitor ─── periodic health checks and auto-fix │
│   LocalConnection ─── file-system based communication    │
│   SkillManager ─── async plugin loading                   │
└──────────────────────────────────────────────────────────┘
```

## Installation and startup

Auto is part of the `twinkle-client` package:

```bash
pip install twinkle-client
```

### Command-line usage

```bash
# Basic startup (uses the default local Ollama endpoint)
twinkle-auto

# Specify the LLM backend
twinkle-auto --llm-base-url http://localhost:11434/v1 --llm-model qwen3.5

# Connect to an existing training run
twinkle-auto --run-id my-grpo-run

# Use a remote API (e.g. an OpenAI-compatible endpoint)
twinkle-auto --llm-base-url https://api.example.com/v1 --llm-api-key sk-xxx --llm-model gpt-4o

# Enable debug logging
twinkle-auto --verbose
```

It can also be run as a Python module:

```bash
python -m twinkle_client.auto
```

### CLI arguments

| Argument | Environment variable | Default | Description |
|------|---------|--------|------|
| `--run-id`, `-r` | `TWINKLE_AUTO_RUN_ID` | None | Connect to an existing training run |
| `--llm-base-url` | `TWINKLE_LLM_BASE_URL` | `http://localhost:11434/v1` | LLM API base URL |
| `--llm-model` | `TWINKLE_LLM_MODEL` | `qwen3.5` | LLM model name |
| `--llm-api-key` | `TWINKLE_LLM_API_KEY` | `not-needed` | LLM API key |
| `--verbose`, `-v` | `TWINKLE_AUTO_VERBOSE` | `False` | Enable DEBUG logging |
| `--version`, `-V` | — | — | Print the version and exit |

## Chat agent

At the core of Auto is an **LLM-driven tool-calling agent** (`AgentLoop`) that handles natural-language commands through an OpenAI-compatible API. The agent keeps a conversation history and trims it automatically (keeping the most recent 50 messages), and supports up to 10 rounds of tool calls per interaction.

### What you can say

**Training lifecycle:**
- *"List my training runs"*
- *"Start a new GRPO training on gsm8k with Qwen3.5-4B"*
- *"Pause the current run"*
- *"Resume training"*
- *"Stop training"*

**Server management:**
- *"Start the server with Qwen3.5-4B and a 2-GPU Qwen3.5-72B sampler"*
- *"Shut down the server"*
- *"How many GPUs are available?"*

**Monitoring and analysis:**
- *"How is training going?"*
- *"Show reward-related metrics"*
- *"What is the recent loss trend?"*

**Search:**
- *"Search for math datasets"*
- *"Find Qwen models on ModelScope"*

### Available tools

The agent has 14 built-in tools (`twinkle_client.auto.agent.tool_schemas.TOOL_SCHEMAS`):

| Tool | Description |
|------|------|
| `list_training_runs` | List all training runs |
| `get_training_status` | Get detailed status and recent metrics |
| `start_server` | Start the Ray cluster + Twinkle Server (idempotent) |
| `shutdown_server` | Shut down the server and release GPU resources |
| `start_training` | Create and start a new training run |
| `select_run` | Switch monitoring to another run |
| `pause_training` | Pause training (SIGKILL; the server keeps its state) |
| `resume_training` | Resume training by relaunching the client script |
| `stop_training` | Stop training (SIGTERM; saves a checkpoint) |
| `update_script` | Update the training script (with version archiving) |
| `list_supported_models` | Query the models supported by the server |
| `search_datasets` | Search datasets on ModelScope |
| `search_models` | Search models on ModelScope |
| `get_cluster_info` | Get GPU/cluster resource information |

### Server startup

The `start_server` tool automates a multi-step flow:

1. **GPU detection** — `nvidia-smi` hardware scan
2. **GPU allocation** — split GPUs between the training model and the sampler
3. **Config generation** — create `server_config.yaml` automatically
4. **Ray cluster startup** — multi-node GPU partitioning with isolated `CUDA_VISIBLE_DEVICES`
5. **Server startup** — launch Twinkle Server as a background process
6. **Health check** — poll `/api/v1/healthz` until it is ready

Multi-model topologies are supported: 1 training model + N sampler/teacher models.

### Skills system

Auto can load extensible skill plugins from three sources:

1. **Bundled skills** — included in `twinkle_client/skills/bundled/`
2. **User local skills** — `~/.cache/twinkle/auto/skills/local/`
3. **Community skills** — fetched from ModelScope (best effort, 10-second timeout)

Skills are loaded asynchronously after startup and injected into the agent's system prompt. The agent is usable before the skills finish loading.

## Training monitor (auto-fix)

`TrainingMonitor` is a background service that runs every **30 seconds**, collects all available signals for the current training run, and submits them to the LLM for analysis.

### Collected signals

- **Process status**: alive / dead / unknown
- **Tail of output.log**: last 1500 characters (tracebacks are extracted preferentially)
- **Metrics**: most recent entry + first-half vs second-half trend analysis
- **Stall duration**: seconds since the last metric was produced
- **Current train.py**: full script source (for precise fixes)

### Decision framework

The LLM classifies each check as one of three actions:

| Decision | Trigger | Action |
|------|---------|---------|
| **LGTM** | Training is progressing normally | No action |
| **WARNING** | Loss plateau, reward hacking, KL blowup, etc. | Report the observation to the user |
| **FIX** | Script crash, process death with a traceback | Auto-fix and restart |

### Auto-fix flow

When a FIX is needed:

1. The LLM outputs a diagnosis + the full fixed script
2. The monitor archives the old `train.py` as `train_v{N}.py`
3. Writes the fixed script as the new `train.py`
4. Relaunches training through `resume_training`
5. Resets the stall tracking

Safety guards:
- At most **3 auto-fix attempts per run** (prevents infinite retry loops)
- Fix attempts are tracked by `run_id`
- Snapshot deduplication avoids repeated analysis of an unchanged state

## File-based connection layer

Auto communicates with the training process through the local file system:

```
~/.cache/twinkle/{run_id}/
├── meta.json       — run metadata (model_id, config, status, pid)
├── metrics.jsonl   — one JSON object per step (appended incrementally)
├── output.log      — merged stdout+stderr of training
├── train.py        — current active training script
└── train_v{N}.py   — archived historical script versions
```

### Training control model

In Server mode, Twinkle Server keeps all model/optimizer state in GPU memory:

- **Pause** = kill the client process (SIGKILL) — server state is kept
- **Resume** = relaunch the client script — training continues without interruption
- **Stop** = SIGTERM — triggers a checkpoint save, then exits
- **Shut down server** = release GPU resources, **destroy** the model state

## TrainingRuntime (script integration)

Training scripts integrate with Auto through `TrainingRuntime`:

```python
from twinkle_client.auto.runtime import TrainingRuntime

rt = TrainingRuntime(run_id='my-grpo-run')
rt.start(model_id='Qwen/Qwen3.5-4B', config={'lr': 1e-5})
rt.register_graceful_shutdown(model, dataloader)

for step, batch in enumerate(dataloader):
    # ... training logic ...
    rt.log_metrics(step=step, loss=loss, reward=reward, grad_norm=gn, lr=lr)
    rt.log(f'Completed step {step}, loss={loss:.4f}')

rt.finish()
```

### Core methods

| Method | Description |
|------|------|
| `start(model_id, config, script_path)` | Initialize the run directory and metadata |
| `log_metrics(**kwargs)` | Write a metric entry to `metrics.jsonl` |
| `log(message)` | Print a log message (captured into `output.log`) |
| `get_resume_info()` | Get `last_step` for resuming from a checkpoint |
| `finish(status)` | Mark training as finished and close files |
| `register_graceful_shutdown(model, dataloader)` | Register a SIGTERM handler that saves a checkpoint |

### Resume support

`TrainingRuntime` automatically saves training progress to `meta.json` (writes are throttled to once every 5 seconds). The script can use `get_resume_info()` to resume from the last saved step:

```python
rt = TrainingRuntime(run_id='my-run')
resume = rt.get_resume_info()
global_step = resume['last_step']

if global_step > 0:
    dataloader.skip_consumed_samples(global_step * BATCH_SIZE)
    print(f'从 step {global_step} 恢复训练')
```

### Graceful shutdown

After `register_graceful_shutdown()` is called, a SIGTERM handler is installed:

1. Save the model checkpoint (LoRA weights + optimizer state)
2. Save the data loader position (`consumed_train_samples`)
3. Log the checkpoint path
4. Mark training as `stopped` and exit

## Logging

All logs are written to `./auto.log` (current working directory):

- Rotates at 5MB, keeps 3 backups
- **No console output** — everything goes to the log file
- Use `--verbose` to enable DEBUG-level logging
