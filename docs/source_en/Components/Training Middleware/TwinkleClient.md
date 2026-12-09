# TwinkleClient

`TwinkleClient` is the Python client for interacting with the Twinkle REST API. It manages sessions, training runs, and checkpoints.

## Initialization

```python
from twinkle_client import init_twinkle_client

client = init_twinkle_client(
    base_url='http://localhost:8000',   # reads TWINKLE_SERVER_URL when not passed
    api_key='your-api-key',             # reads TWINKLE_SERVER_TOKEN when not passed
    route_prefix='/twinkle',            # API route prefix
    session_heartbeat_interval=10,      # heartbeat interval (seconds)
    session_metadata={'user': 'alice'}, # optional session metadata
)
```

`init_twinkle_client` calls `TwinkleClient.connect(...)`: it writes `base_url` and `api_key` into the shared context (client objects created afterwards use them automatically), calls `create_session` on the server to create a session and binds the `session_id` to the context, which later requests carry in the `X-Twinkle-Session-Id` header; finally it starts a background thread that touches the session every `session_heartbeat_interval` seconds. The `TwinkleClient` constructor only accepts an already connected `transport`; use it directly only when you need a custom connection process.

## Component factories

The factory methods on the client inject `transport` into the components explicitly, binding the components to that client rather than to the shared context:

```python
model = client.model('Qwen/Qwen3.5-4B')                       # MultiLoraTransformersModel
sampler = client.sampler('Qwen/Qwen3.5-4B')                   # vLLMSampler; the creation request is sent to the server at construction
dataset = client.dataset('LazyDataset', rows)                # the first argument is a class name or class in twinkle_client.dataset
dataloader = client.dataloader(dataset, batch_size=4)
```

## Health check

```python
is_healthy = client.health_check()  # returns True/False
capabilities = client.get_server_capabilities()  # supported models
```

## Training runs

```python
# List training runs
runs = client.list_training_runs(limit=20, offset=0)

# List with a pagination cursor
runs, cursor = client.list_training_runs_with_cursor(limit=20)

# Get a specific run
run = client.get_training_run(run_id='run_abc123')

# Find by base model
qwen_runs = client.find_training_run_by_model('Qwen/Qwen3.5-4B')
```

## Checkpoints

```python
# List the checkpoints of a training run
checkpoints = client.list_checkpoints(run_id='run_abc123')

# Get a checkpoint path
parsed = client.get_checkpoint_path(run_id, checkpoint_id)
# parsed.path         → file system path
# parsed.twinkle_path → twinkle:// URI

# Get the latest checkpoint (for resuming training)
latest_path = client.get_latest_checkpoint_path(run_id)

# Delete a checkpoint
client.delete_checkpoint(run_id, checkpoint_id)
```

## Capacity and weight information

```python
# LoRA capacity
capacity = client.get_capacity_info()
# capacity.max_loras, capacity.used_loras, capacity.free_loras

# Weight metadata
info = client.get_weights_info('twinkle://run_id/weights/checkpoint')
# info.base_model, info.is_lora, info.lora_rank
```

## Cleanup

The SDK releases the training handles created by this client when the script exits normally or leaves a `with` block. Call `client.close()` to release them early in a notebook. The client waits briefly for release before stopping its heartbeat and closing its connections. The server lets accepted training requests and checkpoint saves finish before reclaiming resources. If the process is killed, the server reclaims training resources when their leases expire.
