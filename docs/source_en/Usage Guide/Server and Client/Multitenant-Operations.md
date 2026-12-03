# Multi-tenant Operations

## Configure observability

Both local and self-hosted deployments follow the [training operations startup steps](https://github.com/modelscope/twinkle/tree/main/cookbook/observability#start-the-training-operations-dashboard).
This Compose setup runs Collector, Tempo, Loki, Mimir, and Grafana with persistent storage.
Point `telemetry.otlp_endpoint` at a Collector that the Runtime can reach. Configure the
retention period and the storage backend as your deployment needs; the example keeps 30 days of data. Mimir's TSDB and working directory use a supported block storage.
Restrict access to the Collector and Redis, and enable Grafana login authentication.

All Runtime processes use the same `TWINKLE_TELEMETRY_USER_ID_KEY`. This random key is independent of
`TWINKLE_TOKEN_SALT`. When the key is not configured, per-user attribution and the Redis snapshot are paused. After a rotation, new fingerprints are generated;
existing telemetry and old sessions that were already attributed keep the original fingerprint until the retention period ends or the session is rebuilt.
Checkpoint directories follow the existing rules.

## Redis permissions

Configure a separate read-only account for Grafana that connects to the Redis database used by the Runtime.
When you configure the dashboards and the ACL, all three keys must carry the actual `persistence.key_prefix`.
The example below applies to an empty prefix and the Redis default database.

```text
ACL SETUSER twinkle-grafana reset on >DEPLOYMENT_SECRET ~admin:index:sessions ~admin:index:trainings ~admin:index:sampling +get
```

Provide the password through a secrets management service. Query the three operations keys for real with the
Grafana data source, and verify that the same account is refused when it reads business keys,
writes, or enumerates with SCAN or KEYS. The cleanup leader of the Runtime refreshes on
`metrics_update_interval`, every 15 seconds by default. The snapshot carries the generation time,
and its TTL is three refresh periods rounded up to whole seconds. An empty snapshot has an empty row list and zero counts.
Requests without a token are grouped as "Unassigned" in usage and details; filter them with `unassigned`.

## Find trainings and troubleshoot

1. Select the time range first, and find the training in **Current trainings** or **Recent training activity**.
   **Training snapshot** shows the last refresh and the current training count before filtering.
   A snapshot that has been refreshed with a count of zero means there is no training at the moment. A count above zero with an empty filtered table means nothing matched.
   **Unavailable** means the snapshot is missing or stale. A data source error means the read from Redis failed.
   Historical logs and traces can still be queried separately.
2. Click **Training ID** to open **Training task logs** for that training in the selected time range.
   GRPO rollouts generated from a checkpoint that the training published show as `sample`.
   Sampling with the base weights has no checkpoint training ID. Use **Log outcome** to find failures, timeouts, or rejections. When you need to see longer logs, go to **Explore** from the panel menu.
3. Expand a log and click **View trace**, or open **Runtime task traces** to find the task.
   The execution span shows the queueing, the execution, the result, and the error type. When you know the task ID, query
   `{ span.twinkle.task_id = "req_..." }` in Tempo, or
   `{service_name="runtime-service"} | twinkle_task_id = "req_..."` in Loki.
   **Logs for this span** on the span finds logs by task ID.
   Open **Node GPU utilization** or **Node CPU utilization** from **Links**
   to see the resource curves of the node where the execution ran.

## View tenant usage and resources

- **User fingerprint prefix** accepts a full fingerprint or a prefix; copy it from
  `twinkle.tenant_fingerprint` in a task trace. **Base model** and the fingerprint filter trainings and usage.
  **Training ID** filters the training and diagnostics sections. **Resource node** filters node resources.
  Queue depth aggregates all tenants and models. After the optional Ray metric collection is enabled,
  **Serve ingress wait p95** shows the time spent waiting for an HTTP replica to be assigned, and **Serve ingress waits over 1 s**
  shows the estimated number of requests that waited more than one second in each five-minute window. **Compute queue wait p95** is measured from the moment the task is accepted.
  When sampling is slow, open the task trace and look at `sampler.wait_for_replica`. It records the time the sampling pool waited for an available replica,
  including cold start. After the original connection drops, this wait is still recorded in full.
- Usage counts only accepted training compute and regular sampling. Retried replays count once. When Twinkle's
  `sample` or `asample` is retried manually after a timeout, reuse the original
  `idempotency_key` and the same input within the receipt retention period. Input tokens are the number of token ids present at acceptance;
  the Tinker SDK initialized through `init_tinker_client()` reuses the same sampling sequence number on automatic retry.
  Execution seconds are the sum of task execution time across replicas. Interval totals are estimated with the Prometheus
  `increase()`, which needs at least two samples per time series. If the first sample of a new time series already carries a cumulative value,
  that part of the usage may be undercounted, and tenants with few requests run into this easily. Heartbeats and result polling are shown separately;
  their rates and the Runtime HTTP p95 both aggregate all tenants.
- **Business admission rejections / second** are broken down by rate limit, quota, and insufficient capacity.
  A failed training creation may come back as an HTTP 200 that carries a failure receipt. A replay or repeated polling of the same receipt counts once.
  **Recorded business rejections** shows the latest cumulative value reported by the running processes, so the first rejection is visible too.
  The existing HTTP 429 metrics can be queried in Explore.
- The deployment sets two reference lines: request rate and input token rate. Grafana uses the same reference lines for all tenants,
  highlighted by the five-minute rate.
- CPU and GPU are reported once per node and per scrape destination; process RSS is reported per process.
  The GPU panels show physical cards by node and UUID. Confirm that the model has exclusive use of the device before you attribute full-card usage.
- **Drilldown → Traces** uses Tempo local-blocks to aggregate span rates, errors, and durations by service and other attributes.
  **Drilldown → Logs** browses services and labels.
  **Last Runtime metric received** tells whether metrics are reported on time; check logs and traces separately.

## Maintenance entry points

| Field | Source and purpose |
| --- | --- |
| `base_model` | The model name published by the deployment configuration, used to filter usage and trainings. |
| `training_id` | Written by the training handle when the task is enqueued. A regular rollout is associated with the training through the checkpoint the caller published. |
| `task_id` | The ID of an accepted task, called `request_id` in the receipt, used to correlate spans and task logs. |
| `tenant_fingerprint` | The fingerprint of the token. With a telemetry key configured, requests without a token are recorded as `unassigned`. |

When a panel has no data, check **Last Runtime metric received** first, then verify the Runtime export address and the
Collector logs. Then query Mimir metrics, Loki logs, or Tempo traces separately, and finally check the Grafana filters.
Redis provides the current resource table; when Redis is temporarily unreadable, historical logs and traces can still be queried.

Keep the Runtime workers at the default INFO level so that **Recent training activity** and **Training task logs**
show regular tasks. With `LOG_LEVEL=WARNING`, INFO task events do not reach Loki.
Expand a task log in Loki Explore to see the source Python module through `scope_name`.

To take over the code, start from `twinkle_server/telemetry/worker_init.py` (process start and stop),
`twinkle_server/task_queue/types.py` (task correlation fields), and `twinkle_server/task_queue/worker.py`
(admission metrics and execution span); the source is under `twinkle_cs/server/src/`. HTTP metrics are counted hop by hop; business rejections are counted at the source that returns the error or when the failed training receipt is first written.
The task terminal state is recorded after admission. `ResourceMetricsCollector` collects node CPU/GPU and process memory.
`ResourceSnapshotPublisher` publishes the current business state from the cleanup leader.

## Verify the deployment

After you confirm that the Runtime's metrics, logs, and traces reach the backend, check the retention period and query the saved samples after a restart.
Verify Grafana authentication, Redis permissions, and device identification. Use the Twinkle and Tinker clients through the deployed API
address to verify session creation, heartbeat, sampling, and result collection.
