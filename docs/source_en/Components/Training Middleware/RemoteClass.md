# RemoteClass

Components that support Ray and HTTP remote execution are all decorated with `@remote_class` and `@remote_function`. The decorators intercept the class's construction and method calls: in Ray mode construction is turned into worker execution, and method calls dispatch inputs and collect outputs as declared. The component code itself is written like a single-machine program: call a method, get a return value. Ray, pools, routing, and replicas all disappear behind the decorators and `twinkle.initialize`.

```python
from twinkle import remote_class, remote_function

@remote_class(execute='first')
class MyComponent:

    def __init__(self, **kwargs):
        ...

    @remote_function(dispatch='slice_dp', collect='first')
    def func(self, *args, **kwargs):
        ...
        return ...
```

Calling it:

```python
import twinkle
from twinkle import DeviceGroup

device_groups = [DeviceGroup(name='default', ranks=4, device_type='cuda')]
twinkle.initialize('ray', groups=device_groups)

_my_component = MyComponent(remote_group='default')
_my_component.func(...)
```

This creates a group named `default` with 4 GPUs in the Ray cluster and constructs `MyComponent` in that group. In `local` mode, when `remote_group` is not passed at construction, or when `remote_group` is the current worker, the class is constructed in-process and the decorators do not change the calling semantics.

## remote_class

| Parameter | Meaning |
|---|---|
| `execute` | `'all'` (default) constructs on all workers in the group; `'first'` only on worker 0 (single-point components such as Dataset and DataLoader); `'peer'` only on the peer worker |
| `max_concurrency` | How many of the class's methods one worker runs at the same time. `None` uses Ray's default of 1 (concurrent calls queue up serially). Raise it only when the methods tolerate parallel execution: it does not work for classes holding NCCL collectives, since two collectives interleaving on the same rank deadlock |

Keywords at construction: `remote_group` (a group name, or a shared `DeviceGroup` view of initialized devices), `max_concurrency` (overrides the decorator declaration), and `call_timeout` (bounds actor creation and calls to methods without a declared method-level timeout). All three are read by infra and are not passed into the component constructor.

## remote_function

| Parameter | Meaning |
|---|---|
| `dispatch` | How inputs are dispatched: `'slice'` (default) splits list input evenly across workers (non-list input is dispatched in full); `'all'` gives every worker the same input; `'slice_dp'` splits by the `device_mesh`'s data-parallel ranks; a callable for custom behavior |
| `execute` | `'all'` (default) / `'first'` / `'peer'` |
| `collect` | How outputs are collected, see below |
| `sync` | When `True`, executes synchronously: the caller waits for all ranks and the return value is materialized in the calling process. Use it only for one-off calls whose result is read right away (save / resume / add_adapter), not on the training path: a large return (full-vocabulary logits) lands on the driver |
| `lazy_collect` | Whether collection is deferred: with `True`, results are not expanded on the driver but dereferenced lazily on the worker that needs them; `None` (default) follows the global setting of `twinkle.initialize(lazy_collect=...)` (default `True`). Set it explicitly to `False` for methods like loss and metric, whose network payload is small and which are read on the driver |
| `timeout` | Timeout in seconds for `ray.get()` when collecting results; methods without a declaration fall back to the instance's `_ray_get_timeout` |
| `enable_continous_work` | Request-level routing instead of batch splitting: list arguments are sent one request at a time to the least busy replica (results returned in caller order), and a non-list call counts as one request. Replicas are the pool's ACTIVE members; a replica that is going offline or already dead gets its requests re-submitted elsewhere. With `lazy_collect=True` it returns a `concurrent.futures.Future` (in local mode too, running on the instance's thread pool). Requires the class to declare `max_concurrency > 1`. Re-submission is at-least-once, so the method must tolerate being called twice for the same request |
| `sticky_key` | Session affinity: calls with the same key are pinned to the same replica. The value is a `'param.field.path'` string (read from the bound argument) or a `(args, kwargs) -> key` callable. Bindings live in the caller's process (LRU + idle expiry) and are rebound after the replica disappears. Must be used together with `enable_continous_work=True` |
| `stash` | Channels of the return value that stay in reference form and are not materialized on the caller: in a mixed return (light + heavy), the light half is read by the caller and the heavy half is kept as a reference to pass to the next remote call. Tuple channels are promoted by position, dict channels by key, and list channels element by element; `True` treats the whole return value as one channel (passing a bare list payload element by element), and `False` / `None` does not stash. Declared on `__iter__`, it applies to every batch produced by `__next__` |
| `offload_blocking` | Runs the worker method body on the instance's thread pool instead of the actor event loop, for synchronous methods that block for a long time (such as waiting for a weight transfer to be received). Ray turns a class with `async def` into an asyncio actor, and synchronous methods run on the event loop by default; a blocking body monopolizes that loop, and other calls in the group (such as `resume_generation` in the weight-sync `finally`) queue forever. Only changes the ray remote path; local mode is unchanged |

Values of `collect`:

| Value | Meaning |
|---|---|
| `'none'` (default) | Returned as is |
| `'flatten'` | Flattens the results of all workers into one list, mimicking the return structure of a single worker |
| `'mean'` | Averages the results of all workers |
| `'first'` | Returns only the first worker's result (cases where every worker executes and the output is the same, such as getting a length) |
| `'last_pp_first'` | Returns the result of the last pipeline stage |
| `'tensor_dict'` | Merges the output dicts of all workers (model forward output) |
| `'dp_flatten'` | First deduplicates the lists of all workers by data rank, then flattens |
| callable | Custom collection with the signature `(result, device_mesh=...)` |

When workers return tuples (except with `'none'`), each position is collected separately and a list of per-position results is returned; `'mean'` averages dict values by key (keys that cannot be averaged keep their lists as is); `'none'` unwraps to that worker's return value when there is only one worker, so the return type is the same in local and ray deployments.

Signatures of custom dispatch and collection:

```python
def _dispatcher(length, i, args, kwargs, device_mesh):
    # length is the number of workers, i is the current rank, device_mesh belongs to the target component
    return _args_rank, _kwargs_rank

def _collect(all_results, device_mesh):
    return ...
```

> Replica lifecycle (health checks, `add_workers` / `remove_workers`, pressure) is attached by infra to the pool class; scaling logic is not written in the component class body, and components do not import ray or operate on worker pools or routing.
