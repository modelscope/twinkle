# Twinkle Java Client

Java 17 client for the Twinkle 5.0 client/server protocol. It is a synchronous HTTP
client (OkHttp + Gson) that mirrors the Python `twinkle-client` resource surface:
sessions, training handles, sampling, remote datasets / data loaders / processors.
No Python runtime is needed on the client host.

## Requirements

| | |
|---|---|
| JDK | 17 or newer |
| Maven | 3.8 or newer |
| Server | Twinkle 5.0, mounted under `/api/v1` |

## Build

```bash
mvn -f twinkle_cs/java-client/pom.xml verify
```

To install the artifact into the local Maven repository:

```bash
mvn -f twinkle_cs/java-client/pom.xml install
```


## Quick start

### 1. Start a CPU-only server (optional)

The repository ships a mock fixture that needs no GPU, torch, vLLM or Megatron.
From the repository root:

```bash
pip install -e .
pip install -e twinkle_cs/server
twinkle-server launch --config tests/server/fixtures/server_config_mock.yaml
```

Its model id is `mock-model` and the HTTP endpoint is `http://127.0.0.1:8000`.

> If sampler startup fails with `SamplerManagement.__init__() got multiple values for
> argument 'enable_router_replay'`, the base branch has a known server bug
> (`sampler/app.py` passes `queue_config` positionally); patch it or use a server build
> that includes the fix.

### 2. Connect

```java
import io.github.modelscope.twinkle.TwinkleClient;

public final class Main {
    public static void main(String[] args) {
        try (TwinkleClient client = TwinkleClient.builder()
                .baseUrl("http://127.0.0.1:8000")
                .apiKey("EMPTY_TOKEN")
                .build()) {
            if (!client.healthCheck()) {
                throw new IllegalStateException("Twinkle server is not healthy");
            }
            System.out.println("session: " + client.sessionId());
            System.out.println("protocol: " + client.serverCapabilities().protocolVersion());
            System.out.println("free LoRA slots: " + client.capacityInfo().freeLoras());
        }
    }
}
```

`baseUrl` is normalised: `/api/v1` is appended when missing. `apiKey` defaults to
`EMPTY_TOKEN`, which is what a local server without auth expects.

### 3. Train and sample

```java
// Training: open one remote model and bind one training handle.
ModelClient model = client.models().open("mock-model");
TrainingHandle handle = model.addAdapter("demo", null);   // null config = full-parameter
model.forwardBackward(inputs);                            // inputs: JsonElement batch (see SelfCognitionTest)
model.clipGradAndStep(1.0, 2);
SaveResponse saved = model.save("demo", true);
model.removeAdapter("demo");

// Sampling: open one remote sampler and submit a request.
SamplerClient sampler = client.samplers().open("mock-model");
List<SampleResult> samples = sampler.sample(request);     // request: SampleRequest (see SampleTest)
```

Runnable `main()` demos (they are demos, not JUnit tests) live under
`src/test/java/io/github/modelscope/twinkle/`:
`SelfCognitionTest` (training loop), `MultiModalTrainingTest` (multimodal training),
`SampleTest` (sampling). Replace the placeholder `baseUrl` / `apiKey` and run `main()`.

## Configuration

| Builder option | Default | Meaning |
|---|---|---|
| `baseUrl` | `http://127.0.0.1:8000` | Server root; `/api/v1` is appended when missing |
| `apiKey` | `EMPTY_TOKEN` | Bearer token sent as `Authorization` and `Twinkle-Authorization` |
| `routePrefix` | `/twinkle` | Management API route prefix |
| `connectTimeout` | 30s | TCP connect timeout |
| `requestTimeout` | 90s | Default per-request read/write/call timeout |
| `retrieveTimeout` | 90s | One `retrieve_future` long poll |
| `heartbeatInterval` | 10s | Session heartbeat period |
| `sessionMetadata` | empty | Metadata stored with the server-side session |
| `existingSessionId` | none | Reuse an existing server session instead of creating one |


## Supported scope

| Capability | Status |
|---|---|
| Sessions, heartbeat, health, capabilities, capacity | ✅ |
| Training runs and checkpoint queries | ✅ |
| Adapter lifecycle, forward family, optimizer/scheduler steps, save/load/resume, plugin setters, metrics | ✅ |
| Sampling (`sample`, `set_template`, `apply_patch`, `add_adapter_to_sampler`) | ✅ |
| Remote datasets (all five kinds), data loader, input processor | ✅ |
| Data plane (`DataPlaneClient`, `*_from_data_plane`, `sample_to_data_plane`) | ⛔ |
| `upload_to_hub` | ⛔ |
| `save_tracked`, sampling `on_outcome_unknown`, `retrieve_task` | ⛔ |
| `task_head_temperatures`, `unload_adapter_paths`, `pack_dataset` | ⛔ |
| Asynchronous API | ⛔ (the client is synchronous; wrap calls in `CompletableFuture`) |

