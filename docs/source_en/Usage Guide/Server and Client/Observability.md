# Observability

Twinkle Server provides full observability support through OpenTelemetry, covering three dimensions: traces, metrics, and logs.

## Quick start

### 1. Start the observability stack

For local development, build and start a standalone LGTM image with Docker Compose. The image ships the OTel Collector, Prometheus, Tempo, Loki, Grafana, and the Twinkle Server Overview dashboard.

```bash
cd cookbook/observability
docker compose up -d --build
```

Services available after startup:

| Service | Address | Purpose |
|------|------|------|
| Grafana | `http://localhost:3000` | Dashboards and data exploration |
| OTLP gRPC | `localhost:4317` | Point Twinkle's `otlp_endpoint` here |
| OTLP HTTP | `localhost:4318` | Same as above, over HTTP instead |

### 2. Configure the server

Enable telemetry in `server_config.yaml`:

```yaml
telemetry:
  enabled: true
  otlp_endpoint: http://localhost:4317
```

### 3. Install dependencies

```bash
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp
```

### 4. Start the server

```bash
twinkle-server launch -c server_config.yaml
```

### 5. Open Grafana

Open `http://localhost:3000`. The default account is `admin` / `admin`.

## telemetry configuration fields

| Field | Type | Default | Description |
|------|------|--------|------|
| `enabled` | bool | `false` | Whether to enable the telemetry pipeline |
| `service_name` | str | `twinkle-server` | Service name to report |
| `otlp_endpoint` | str | `http://localhost:4317` | gRPC address of the OTel Collector |
| `debug` | bool | `false` | When `true`, prints spans/metrics to the console (does not go through OTLP) |
| `export_interval_ms` | int | `30000` | Metric export interval (milliseconds) |
| `resource_attributes` | dict | `{}` | Resource attributes attached to all telemetry data |

## Built-in Grafana dashboard

The preconfigured **Twinkle Server Overview** dashboard contains the following panels:

- HTTP request rate and P95 latency (grouped by Gateway / Model / Sampler / Processor)
- Number of active resources (sessions, models, sampling sessions, futures)
- Task queue depth, execution P95, wait time P95
- Rate-limit rejections and task completion status counts

## Metric naming reference

Twinkle uses dot-separated OpenTelemetry metric names. The Prometheus OTLP receiver converts dots to underscores and appends `_total` to monotonic counters:

| OpenTelemetry name | Prometheus name |
|------------------|---------------|
| `twinkle.http.requests.total` | `twinkle_http_requests_total` |
| `twinkle.http.request.duration_seconds` | `twinkle_http_request_duration_seconds_bucket` |
| `twinkle.queue.depth` | `twinkle_queue_depth` |
| `twinkle.task.execution_seconds` | `twinkle_task_execution_seconds_bucket` |
| `twinkle.task.wait_seconds` | `twinkle_task_wait_seconds_bucket` |
| `twinkle.rate_limit.rejections.total` | `twinkle_rate_limit_rejections_total` |
| `twinkle.tasks.total` | `twinkle_tasks_total` |
| `twinkle.sessions.active` | `twinkle_sessions_active` |
| `twinkle.models.active` | `twinkle_models_active` |
| `twinkle.sampling_sessions.active` | `twinkle_sampling_sessions_active` |
| `twinkle.futures.active` | `twinkle_futures_active` |

> The `*.active` resource gauges hold absolute values. Do not apply `rate()` or `increase()` to them.

## Tracing

Twinkle's spans use the namespace `twinkle.server.<component>` (Gateway / Model / Sampler / Processor). Each request carries the `twinkle.session_id` and `trace_id` correlation keys, which supports end-to-end tracing across deployments.

In Grafana, switch the data source to Tempo to search traces by service name or span name.

## Production deployment notes

[Multi-tenant operations](Multitenant-Operations.md) provides a Compose example that runs Collector, Mimir, Tempo, Loki, and Grafana with persistent storage. Point `telemetry.otlp_endpoint` at a Collector that the Runtime can reach. The Megatron launch entry reads the Runtime configuration through `--server-config`.

## FAQ

**Grafana shows "No data"**
- Confirm `telemetry.enabled: true`
- Confirm that `Telemetry initialized (service=..., debug=..., otlp_endpoint=...)` appears in the worker logs
- Set `debug: true` to confirm on the console that spans are produced, then switch back to `debug: false`

**Twinkle cannot connect to the Collector**
- `otlp_endpoint` must be reachable from the Twinkle process. If Twinkle runs in another container, use an address inside the Docker network such as `http://twinkle-lgtm:4317`

**Resource gauges stay at 0**
- Only the cleanup-leader worker pushes resource counts. If they are still 0 after `export_interval_ms × 2`, check the logs for a "became cleanup leader" message

## Cleanup

```bash
cd cookbook/observability
docker compose down -v   # -v also deletes the data volumes
```
