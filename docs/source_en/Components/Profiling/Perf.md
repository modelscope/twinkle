# Perf

`twinkle.perf` provides per-stage and per-module timing statistics for training. It consists of three parts:

- `TimeRecorder`: aggregates wall-clock time of spans by name and nests them into a call tree. The `@timed` decorator and the `with span('name')` block work for both sync and async functions; it is pure Python and can wrap any callable.
- `ModuleProfiler`: a step-gated forward hook profiler that collects activation / parameter statistics from one forward of the selected modules.
- `twinkle.perf.timeline`: converts `TimeRecorder.trace_events` into a Chrome Trace or a text DAG / swimlane report for offline analysis.

The recorder and the profiler are disabled by default; importing them changes no behavior. `Perf` is the process-level unified switch, driven by a single `Perf.initialize`.

## Environment variables

| Variable | Meaning |
|---|---|
| `TWINKLE_PERF` | Set to `1` to enable timing on each rank; `Perf.initialize(actors)` reads this variable when `enabled` is not passed |
| `TWINKLE_PERF_SPEC` | JSON configuration for the module profiler, e.g. `'{"every_n_steps": 20, "collectors": ["activation", "param"]}'`; forwarded as-is to `build_module_profiler` |
| `TWINKLE_PERF_EVERY_N` | When only this variable is set, the profiler is enabled at this step interval and hooks all modules |

The profiler and the timing are two independent switches: forward hooks force device synchronization and cost more than the timing decorator, so without a spec the profiler is not enabled.

## Global switch and collection

```python
from twinkle.perf import Perf

# Register actors and enable; actors is {label: handle}, a single handle, or a list of handles (labeled by class name)
Perf.initialize({'trainer': model, 'sampler': sampler})

for step in range(max_steps):
    ...
    Perf.advance_step()                    # advance one step
    metrics.update(Perf.collect_step_summary())  # dict[str, float] merged across ranks for this window
Perf.shutdown()
```

- `initialize(actors, *, enabled=None, profiler=None)`: each handle in `actors` is a `@remote_class` actor, and the injected `perf_on` reaches all worker ranks. It is idempotent for the same actor, so calling it at the start of each fit in a loop does not register twice. Returns whether perf is enabled. The `select` / `collectors` of `profiler` must be strings because the spec crosses the Ray boundary.
- `advance_step()`: advances the step; `collect_step_summary()` returns the merged metrics of the current window, or `{}` when disabled. Keys are named `perf/stage/*` (timing and bubble) and `perf/module/*` (activation / parameter statistics and profiler overhead), prefixed by label.
- `shutdown()`: turns off perf for all actors, removes the hooks and clears the registry.

## Custom timing

```python
from twinkle.perf import default_recorder, span, timed

@timed
def encode(batch): ...

with span('data'):
    rows = dataloader.next()

print(default_recorder.summary())        # {'wall_s', 'spans': {name: {count, total_s, mean_s, self_s}}, 'tree': [...]}
default_recorder.flat_summary()          # {'perf/<span>/<field>': float}; can be merged directly into step metrics
```

`enable_perf()` / `disable_perf()` switch the recorder at runtime; when disabled, spans and the decorator become no-ops that neither time nor allocate objects.

## Cumulative counters

`CounterRegistry` (process-level instance `default_counters`) complements the recorder: spans answer "which method did the time go to within a window", are aggregated per window and can be disabled; counters answer "how much has accumulated since startup", are always in effect, strictly cumulative and never reset.

```python
from twinkle.perf import default_counters as counters

counters.add('rows', 1)
with counters.time_span('train'):
    ...
mark = counters.snapshot()                 # all current counters
# after one window has passed
deltas = {k: v - mark[k] for k, v in counters.snapshot().items()}
```

`get(name)` reads a single counter; a name that has never been fed reads as `0.0`. The registry is process-local; aggregating worker-side counters onto the driver belongs to the transport layer and is outside this class.

## Offline analysis

```python
from twinkle.perf import chrome_trace, dag_report

events = default_recorder.trace_events()
report = dag_report(events)     # swimlane sequence, gaps between sites, self-time share, bottleneck conclusion and a mermaid DAG
trace = chrome_trace(events)   # Chrome Trace format; importable into chrome://tracing or Perfetto
```
