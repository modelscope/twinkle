# Server

## Ray cluster configuration

Before starting the Server, **you must start and configure the Ray nodes first**. Only after the Ray nodes are configured correctly can the Server allocate and occupy resources (GPU, CPU, etc.) correctly.

### Start Ray nodes

A Ray cluster consists of multiple nodes, and each node can be configured with different resources. The steps are as follows:

#### 1. Start the head node (the first GPU node)

```bash
# Stop the existing Ray cluster, if any
ray stop

# Start the head node with GPUs 0-3, 4 GPUs in total
CUDA_VISIBLE_DEVICES=0,1,2,3 ray start --head --num-gpus=4 --port=6379
```

#### 2. Start worker nodes

```bash
# The second GPU node, with GPUs 4-7, 4 GPUs in total
CUDA_VISIBLE_DEVICES=4,5,6,7 ray start --address=10.28.252.9:6379 --num-gpus=4

# A CPU node (for CPU tasks such as the Processor)
ray start --address=10.28.252.9:6379 --num-gpus=0
```

**Notes:**
- `--head`: marks this node as the head node (the primary node of the cluster)
- `--port=6379`: the port the head node listens on
- `--address=<IP>:<PORT>`: the address of the head node that worker nodes connect to
- `--num-gpus=N`: the number of GPUs available on this node
- `CUDA_VISIBLE_DEVICES`: restricts the GPU devices visible to this node

#### 3. Complete example: a 3-node cluster

```bash
# Stop the old cluster and start a new one
ray stop && \
CUDA_VISIBLE_DEVICES=0,1,2,3 ray start --head --num-gpus=4 --port=6379 && \
CUDA_VISIBLE_DEVICES=4,5,6,7 ray start --address=10.28.252.9:6379 --num-gpus=4 && \
ray start --address=10.28.252.9:6379 --num-gpus=0
```

This configuration starts 3 nodes:
- **Node 0** (head): 4 GPUs (cards 0-3)
- **Node 1** (worker): 4 GPUs (cards 4-7)
- **Node 2** (worker): a CPU-only node

#### 4. Set environment variables

Before starting the Server, set the following environment variables:

```bash
export TWINKLE_TRUST_REMOTE_CODE=0       # Whether to trust remote code (for security)
```

### Node rank in the YAML configuration

In the YAML configuration file, **each component must occupy a separate node**.

**Example configuration:**

```yaml
applications:
  # The model service occupies GPUs 0-3 (physical card numbers)
  - name: models-Qwen3.5-4B
    route_prefix: /models/Qwen/Qwen3.5-4B
    import_path: model
    args:
      nproc_per_node: 4
      device_group:
        name: model
        ranks: 4               # Number of GPUs to use
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 4             # Data parallel size
        # tp_size: 1           # Tensor parallel size (optional)
        # pp_size: 1           # Pipeline parallel size (optional)
        # ep_size: 1           # Expert parallel size (optional)

  # The sampler service occupies GPUs 4-5 (physical card numbers)
  - name: sampler-Qwen3.5-4B
    route_prefix: /sampler/Qwen/Qwen3.5-4B
    import_path: sampler
    args:
      nproc_per_node: 2
      device_group:
        name: sampler
        ranks: 2               # Number of GPUs to use
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 2             # Data parallel size

  # The processor service occupies the CPU
  - name: processor
    route_prefix: /processors
    import_path: processor
    args:
      ncpu_proc_per_node: 4
      device_group:
        name: processor
        ranks: 0               # CPU index
        device_type: CPU
      device_mesh:
        device_type: CPU
        dp_size: 4             # Data parallel size
```
**Important:**
- The `ranks` setting specifies the **number of GPUs** allocated to the component
- The `device_mesh` setting defines the parallel strategy through parameters such as `dp_size`, `tp_size`, `pp_size`, and `ep_size`
- Different components are automatically allocated to different nodes
- Ray schedules each component onto a suitable node automatically based on its resource requirements (`num_gpus` and `num_cpus` in `ray_actor_options`)

## Launch methods

The Server is started through a CLI command together with a YAML configuration file. Installing Twinkle registers the `twinkle-server` command.

### Start the service

```bash
twinkle-server launch --config server_config.yaml
```

You can also invoke it as a Python module:

```bash
python -m twinkle_server launch --config server_config.yaml
```

### CLI subcommands

| Subcommand | Description |
|--------|------|
| `launch` | Starts the Server (blocks until the service shuts down) |
| `check-config` | Validates the configuration file without starting the service |
| `print-config` | Prints the complete validated and normalized configuration (supports `--format yaml\|json`) |
| `clear persistence` | Clears the state data in the persistence backend |

Common arguments:

| Argument | Description | Environment variable |
|------|------|----------|
| `-c, --config` | Path to the YAML configuration file (required) | `TWINKLE_SERVER_CONFIG` |
| `--namespace` | Ray namespace (`launch` only) | `TWINKLE_RAY_NAMESPACE` |

Examples:

```bash
# Validate the configuration (usable in CI to catch bad configurations)
twinkle-server check-config -c server_config.yaml

# Show the fully resolved configuration
twinkle-server print-config -c server_config.yaml --format json

# Clear the persisted state in Redis/files
twinkle-server clear persistence -c server_config.yaml
```

## YAML configuration in detail

The configuration file defines the complete deployment plan of the Server, including the HTTP listener, application components, and resource allocation. The Server supports both Twinkle and Tinker clients, and deploys all service components through one configuration file.

### Complete configuration example (Megatron backend)

```yaml
# HTTP proxy location: EveryNode runs one proxy on each Ray node (recommended for multi-node setups)
proxy_location: EveryNode

# HTTP listener configuration
http_options:
  host: 0.0.0.0        # Listen on all network interfaces
  port: 8000            # Service port

# Observability: push traces/metrics/logs through OTLP
telemetry:
  enabled: true
  otlp_endpoint: http://localhost:4317

# Persistence: storage backend for ServerState (sessions, models, futures, etc.)
#   mode: memory | redis
persistence:
  mode: redis
  redis_url: redis://localhost:6379/0

# Application list: each entry defines one service component deployed on the Server
applications:

  # 1. GatewayServer: the central API service
  # Handles client connections, training run tracking, checkpoint management, etc.
  # route_prefix uses /api/v1, compatible with both Tinker and Twinkle clients
  - name: server
    route_prefix: /api/v1
    import_path: server
    args:
      server_config:
        per_token_model_limit: 3      # Maximum number of models (adapters) each token can be associated with (server-wide)
      supported_models:
        - Qwen/Qwen3.5-4B
    deployments:
      - name: GatewayServer
        max_ongoing_requests: 50
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
          target_ongoing_requests: 128
        ray_actor_options:
          num_cpus: 0.1

  # 2. Model service: hosts the base model
  # Runs training compute such as the forward and backward pass
  - name: models-Qwen3.5-4B
    route_prefix: /api/v1/model/Qwen/Qwen3.5-4B
    import_path: model
    args:
      backend: megatron                                # Model backend: transformers | megatron | mock
      model_id: "ms://Qwen/Qwen3.5-4B"               # ModelScope model identifier
      max_length: 10240
      nproc_per_node: 2                                # GPU processes per node
      device_group:                                    # Logical device group
        name: model
        ranks: 2                                       # Number of GPUs to use
        device_type: cuda
      device_mesh:                                     # Distributed training mesh
        device_type: cuda
        dp_size: 2                                     # Data parallel size
      queue_config:
        rps_limit: 100                                 # Maximum request rate per user token per replica (per second)
        tps_limit: 10000                               # Maximum input token rate per user token per replica (per second)
        max_input_tokens: 10000                        # Maximum input tokens per request
      max_loras: 1                                     # Maximum number of LoRAs loaded per model
    deployments:
      - name: ModelManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
          target_ongoing_requests: 16
        ray_actor_options:
          num_cpus: 0.1
          runtime_env:
            env_vars:
              TWINKLE_TRUST_REMOTE_CODE: "0"

  # 3. Sampler service: inference sampling
  # Runs inference with the vLLM engine and supports LoRA adapters
  - name: sampler-Qwen3.5-4B
    route_prefix: /api/v1/sampler/Qwen/Qwen3.5-4B
    import_path: sampler
    args:
      model_id: "ms://Qwen/Qwen3.5-4B"               # ModelScope model identifier
      nproc_per_node: 2                                # GPU processes per node
      sampler_type: vllm                               # Inference engine: vllm | vllm_async | sglang | sglang_async | torch (mock for testing)
      engine_args:                                     # vLLM engine arguments
        max_model_len: 4096                            # Maximum sequence length
        gpu_memory_utilization: 0.5                    # Fraction of GPU memory to use (0.0-1.0)
        enable_lora: true                              # Support loading LoRA at inference time
        logprobs_mode: processed_logprobs              # logprobs output mode
      device_group:                                    # Logical device group
        name: sampler
        ranks: 1                                       # Number of GPUs to use
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 1
      queue_config:
        rps_limit: 100                                 # Maximum request rate per user token per replica (per second)
        tps_limit: 100000                              # Maximum input token rate per user token per replica (per second)
    deployments:
      - name: SamplerManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
          target_ongoing_requests: 16
        ray_actor_options:
          num_cpus: 0.1
          runtime_env:
            env_vars:
              TWINKLE_TRUST_REMOTE_CODE: "0"

  # 4. Processor service: data preprocessing
  # Runs preprocessing tasks such as tokenization and template conversion on the CPU
  - name: processor
    route_prefix: /api/v1/processor
    import_path: processor
    args:
      ncpu_proc_per_node: 2
      device_group:
        name: model
        ranks: 2
        device_type: CPU
      device_mesh:
        device_type: CPU
        dp_size: 2
    deployments:
      - name: ProcessorManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
          target_ongoing_requests: 128
        ray_actor_options:
          num_cpus: 0.1
```

### Transformers backend

The Transformers backend differs from the Megatron backend only in the `backend` argument of the Model service:

```yaml
  - name: models-Qwen3.5-4B
    route_prefix: /api/v1/model/Qwen/Qwen3.5-4B
    import_path: model
    args:
      backend: transformers                            # Use the Transformers backend
      model_id: "ms://Qwen/Qwen3.5-4B"
      nproc_per_node: 2
      device_group:
        name: model
        ranks: 2
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 2
    deployments:
      - name: ModelManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
          target_ongoing_requests: 16
        ray_actor_options:
          num_cpus: 0.1
```

## Configuration reference

### Top-level fields

| Field | Description |
|------|------|
| `proxy_location` | HTTP proxy location (`EveryNode` or `HeadOnly`) |
| `http_options` | HTTP listener configuration (`host`, `port`) |
| `telemetry` | Observability configuration (`enabled`, `otlp_endpoint`) |
| `persistence` | State persistence configuration (`mode`, `redis_url`) |
| `applications` | List of application components |

> The configuration file uses strict validation (`extra='forbid'`), so any misspelled field name raises an error before startup. Use `twinkle-server check-config -c xxx.yaml` to detect it in advance.

### Application components (import_path)

| import_path | Description |
|-------------|------|
| `server` | Central management service, which handles training runs and checkpoints |
| `model` | Model service, which hosts the base model for training |
| `processor` | Data preprocessing service, which runs tokenization and template conversion on CPU. Each Processor application is pinned to one Serve replica, and the number of CPU workers is set through `ncpu_proc_per_node`. |
| `sampler` | Inference sampling service |

When upgrading an existing multi-replica Processor configuration, set `num_replicas` to `1` and remove the autoscaling configuration. To adjust the processing concurrency, configure `ncpu_proc_per_node` within that replica.

### Model backends (backend)

| backend | Description |
|---------|------|
| `transformers` | Built on HuggingFace Transformers, suitable for most scenarios |
| `megatron` | Built on Megatron-LM, suitable for training extremely large models |
| `mock` | Numpy-only simulated backend, used for CPU-only development and testing |

### device_group and device_mesh

- **device_group**: defines the logical device group and specifies how many GPUs to use
- **device_mesh**: defines the distributed training mesh and controls the parallel strategy

```yaml
device_group:
  name: model          # Device group name
  ranks: 2             # Number of GPUs to use
  device_type: cuda     # Device type: cuda / CPU

device_mesh:
  device_type: cuda
  dp_size: 2           # Data parallel size
  # tp_size: 1         # Tensor parallel size (optional)
  # pp_size: 1         # Pipeline parallel size (optional)
  # ep_size: 1         # Expert parallel size (optional)
```

**Key configuration parameters:**

| Parameter | Type | Description |
|------|------|------|
| `ranks` | int | **Number of GPUs to use** |
| `dp_size` | int | Data parallel size |
| `tp_size` | int (optional) | Tensor parallel size |
| `pp_size` | int (optional) | Pipeline parallel size |
| `ep_size` | int (optional) | Expert parallel size (for MoE models) |

### telemetry

Controls the OpenTelemetry observability pipeline. See [Observability](./Observability.md).

| Field | Type | Default | Description |
|------|------|--------|------|
| `enabled` | bool | `false` | Whether telemetry is enabled |
| `service_name` | str | `twinkle-server` | Service name reported |
| `otlp_endpoint` | str | `http://localhost:4317` | gRPC address of the OTel Collector |
| `debug` | bool | `false` | When `true`, output goes to the console instead of OTLP |

### persistence

Storage backend for ServerState (sessions, models, futures, etc.).

| Field | Type | Default | Description |
|------|------|--------|------|
| `mode` | str | `memory` | `memory` / `redis` |
| `redis_url` | str | — | Required in `redis` mode, for example `redis://localhost:6379` |
| `key_prefix` | str | `""` | Optional global key prefix |

**Environment variable:**

```bash
export TWINKLE_TRUST_REMOTE_CODE=0       # Whether to trust remote code
```

## Configuration validation and migration

The configuration file uses strict validation mode. The following cases raise an error before startup:

- Misspelled or unsupported field names
- Type mismatches (for example, passing a string for `port`)
- Violated cross-field constraints (for example, `persistence.mode: redis` without `redis_url` set)

```bash
# Validate only, without starting the service
twinkle-server check-config -c server_config.yaml
```

**Migrating from the old configuration:**

| Old field | New field |
|--------|--------|
| `use_megatron: true` | `backend: megatron` |
| `use_megatron: false` | `backend: transformers` |

In addition, this refactor adds two top-level fields, `telemetry` and `persistence`, which did not exist in the old version. Add them as needed.

### Upgrade existing checkpoint storage

Run the preflight with the server's checkpoint storage mounted and the same
`TWINKLE_TOKEN_SALT` used by the server. Omit `--save-root` to use
`TWINKLE_DEFAULT_SAVE_DIR` (default `./outputs`). If runs use custom
`save_dir` values, pass the default root and each custom root explicitly.

```bash
twinkle-server migrate-checkpoints --save-root /srv/twinkle/outputs --save-root /mnt/custom
```

Stop every Twinkle deployment that accesses these roots, then rerun the
command as the server user with `--apply`. The command moves checkpoint
directories in place and preserves their `twinkle://` URIs. If it is
interrupted, run the same command again with the same roots before restarting
the server. Verify that the preflight reports zero remaining directories and
metadata files before reopening the service.

### Persistent checkpoint quota

Set the per-token quota in the server YAML. This example gives each token 300 GB. Omit the field to disable the quota.

```yaml
checkpoint_storage_limit_bytes: 300000000000
```

Training checkpoints and named sampler checkpoints share the quota. The server checks the net increase against the currently published checkpoints. Even when a save exceeds the quota, clients can read, resume from, upload, and delete existing checkpoints. Use the same quota configuration for all writers sharing a storage root.

Twinkle `ClientCheckpointManager.sync_weights()` and Tinker's unnamed sampler saves publish temporary rollout weights. These saves and staging files are outside the quota. Each temporary URI identifies one version and can expire after the next publication. To resume training, load a training checkpoint and publish its policy before sampling. Save a named checkpoint when you need to retain a policy or export it later.

Training scripts control the save schedule. Save after a chosen number of optimizer updates and at the end of training. Choose the interval based on how much work can be replayed, the cost of each save, and how many versions to retain.

## Execution time upper bounds

Every backend call has a finite upper bound on its duration. `T` is the effective execution timeout of a task: it equals `execution_timeout` from the task-queue configuration, and takes `3600` seconds when that setting is `0`. `asyncio.wait_for` uses `T`. Ray waits use `R`: this constant is used when a method explicitly declares a timeout, otherwise `T` is used. The default value of `T` is `1800` seconds.

Two **different** upper bounds follow from this, and the two must not be combined into one number:

| Upper bound | Expression | Meaning |
|------|--------|------|
| Record terminal-state bound | `queue_timeout + T` | After this point, the future record of the task is guaranteed to be in a terminal state (`completed`/`failed`). Use it to set alert thresholds and the total polling timeout on the client. |
| Resource release bound | `Collect_Width × R` from the start of execution; `queue_timeout + Collect_Width × R` from submission | After this point, the executor thread occupied by the task and the in-flight call on the model actor are guaranteed to have finished. Use it for capacity planning. |

`Collect_Width = len(self._actors) = world_size = tp × pp × dp`, that is, the number of futures that each `remote_function` result collection waits for. Evidence: the `self._futures` that `LazyCollect._get_result` (`infra/_ray/ray_helper.py`) iterates over come from `_get_workers(self._actors, execute)` (called in `infra/dispatch.py`, defined in `infra/continuous_work.py`), and with `execute='all'` they cover all actors rather than the data-parallel width. Therefore, on a deployment with `tp=8`, the resource release bound counted from the start of execution is `8 × R`, not `R`.

After a task record reaches a terminal state, the per-replica admission gate stays closed for at most an additional `max(0, Collect_Width × R − T)`: at this point the record is already in a terminal state, but a leaked executor thread may still hold the gate until its `ray.get` returns or raises. Tasks that arrive within this window fail fast with a `server`/503 error.

Each persisted future is written with an immutable `absolute_deadline` at creation, so the cleanup result is determined by the task's own contract regardless of which deployment process holds the cleanup lease.

## On-demand training and device reclamation

The training service can load the model when a request arrives and release the device automatically after use. Keep the original `applications` configuration and set the following in the `args` of `import_path: model`:

```yaml
- name: training-qwen
  route_prefix: /api/v1/model/Qwen/Qwen3.5-4B
  import_path: model
  args:
    model_id: ms://Qwen/Qwen3.5-4B
    backend: transformers
    train_mode: lora
    nproc_per_node: 2
    device_group: {name: model, ranks: 2, device_type: cuda}
    device_mesh: {device_type: cuda, dp_size: 2}
    max_loras: 3
    min_replicas: 0
    max_replicas: 2
    idle_timeout_s: 600
    adapter_config:
      adapter_timeout: 30
      adapter_max_lifetime: 36000
```

| Setting | How to use it |
|--------|----------|
| `device_group`, `device_mesh` | Configure the devices and parallelism used by each training instance. Adjust them for the model size and the available devices. Megatron needs at least 2 devices per instance. |
| `min_replicas` | The number of training instances kept at startup. When set to `0`, the first training run has to wait for the model to load. |
| `max_replicas` | The maximum number of training instances to start. |
| `max_loras` | The maximum number of LoRA training runs each instance holds at the same time. LoRA mode only. |
| `idle_timeout_s` | How long a training run stays idle before its handle is released automatically, in seconds. Heartbeats and result polling do not extend this time, and training runs that are queued or executing are not interrupted by it. |
| `adapter_config.adapter_timeout` | How long the client can go without sending a session heartbeat before the training handle is released, in seconds, default `1800`. The SDK sends heartbeats automatically; set it to `null` to disable this check, but the handle still becomes invalid after the session is deleted. |
| `adapter_config.adapter_max_lifetime` | The maximum time a training handle is kept from its creation, in seconds, default `36000` (10 hours). Set it to `null` to remove this limit. |

These three durations control business idleness, heartbeat loss, and maximum lifetime respectively, and none of them substitutes for another. Tasks that are already queued or executing finish first, then the handle is reclaimed. Save checkpoints regularly during long training runs; after the handle expires, you need to create it again and restore the checkpoint explicitly.

The example above provides at most 2 instances, and each instance holds 3 LoRA training runs. Clients are also limited by `server_config.per_token_model_limit`; when several clients use the same token, they share the quota of that token.

To use full-parameter training, change `train_mode` to `full` and remove `max_loras`. Each full-parameter training run uses one instance alone. When the same weights need to serve both LoRA and full-parameter training, configure two model applications, set `train_mode` on each, and use different `name` and `route_prefix` values. Clients select the service through the model alias in the corresponding route. For Hybrid LoRA configuration, see [Hybrid LoRA training](../Hybrid-LoRA-Training.md).

Release the model explicitly after training ends; the Twinkle client can call `remove_adapter()`. After the last training run is released, idle instances beyond `min_replicas` are shut down. Save checkpoints regularly during training; after the handle expires or the service restarts, you need to create the training run again and restore from the checkpoint. When upgrading the server, upgrade the Twinkle SDK as well.

For complete configurations, refer to `cookbook/client/server/transformer/server_config.yaml` and `cookbook/client/server/megatron/server_config.yaml` in the repository.

### Autoscaling of the sampling service

Set the instance count and the scale-up target in the `args` of `import_path: sampler`. For example:

```yaml
nproc_per_node: 1
device_group: {name: sampler, ranks: 1, device_type: cuda}
device_mesh: {device_type: cuda, dp_size: 1}
min_replicas: 2
max_replicas: 4
target_ongoing_requests: 16
idle_timeout_s: 600
```

This configuration loads 2 sampling instances at startup and scales up to at most 4 as requests increase; an extra instance is closed after it has been idle for 600 consecutive seconds, and 2 instances are kept. `target_ongoing_requests` is the target number of in-flight requests per instance; a smaller value makes scaling happen earlier. The device usage of each instance is determined by `device_group` and `device_mesh`, so reserve enough devices for both training and sampling.

Clients keep using the original sampling interface and do not need to specify an instance. The LoRA checkpoint required for sampling is loaded per request; after the service restarts, set runtime configuration such as custom templates again.
