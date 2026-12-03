# RemoteClass

支持 Ray 与 HTTP 远程执行的组件都用 `@remote_class` 和 `@remote_function` 装饰。装饰器拦截类的构造与方法调用：Ray 模式下构造转为 worker 执行，方法调用按声明分发输入、收集输出。组件代码本身按单机程序写——调方法、拿返回值，Ray、pool、路由、副本都消失在装饰器与 `twinkle.initialize` 之后。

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

调用：

```python
import twinkle
from twinkle import DeviceGroup

device_groups = [DeviceGroup(name='default', ranks=4, device_type='cuda')]
twinkle.initialize('ray', groups=device_groups)

_my_component = MyComponent(remote_group='default')
_my_component.func(...)
```

这样就在 Ray 集群里用 4 张卡建了名为 `default` 的组，并把 `MyComponent` 构造在该组中。`twinkle.initialize` 为 `local` 模式、构造时没传 `remote_group`、或 `remote_group` 就是当前 worker 时，类在进程内构造，装饰器不改变调用语义。

## remote_class

| 参数 | 含义 |
|---|---|
| `execute` | `'all'`（默认）在组内所有 worker 上构造；`'first'` 只在第 0 个 worker（Dataset、DataLoader 这类单点组件）；`'peer'` 只在 peer worker |
| `max_concurrency` | 一个 worker 同时跑多少个该类的方法。`None` 用 Ray 默认的 1（并发调用排队串行）。只有方法能容忍并行执行时才调大：持有 NCCL 集合通信的类不行，两个集合通信在同一 rank 上交错会死锁 |

构造时的关键字：`remote_group`（组名或已初始化设备的共享 `DeviceGroup` 视图）、`max_concurrency`（覆盖装饰器声明）、`call_timeout`（限定 actor 创建与未声明方法级超时的调用）。这三个都由 infra 读取，不会传进组件构造函数。

## remote_function

| 参数 | 含义 |
|---|---|
| `dispatch` | 输入如何分发：`'slice'`（默认）把 list 输入均匀切给各 worker（非 list 全量分发）；`'all'` 每个 worker 拿同样的输入；`'slice_dp'` 按 `device_mesh` 的数据并行 rank 切分；callable 自定义 |
| `execute` | `'all'`（默认）/ `'first'` / `'peer'` |
| `collect` | 输出如何收集，见下 |
| `sync` | `True` 时同步执行：调用方等所有 rank 且返回值在调用进程物化。只用于一次性、结果马上要读的调用（save / resume / add_adapter），不要用在训练路径上——大返回（整词表 logits）会落到 driver |
| `lazy_collect` | 是否延迟收集：`True` 时结果不在 driver 展开，而在需要它的 worker 上延迟 deref；`None`（默认）跟随 `twinkle.initialize(lazy_collect=...)` 的全局设置（默认 `True`）。loss、metric 这类网络负载小又要在 driver 读的方法显式设 `False` |
| `timeout` | 收集结果时 `ray.get()` 的超时秒数；未声明的方法回退到实例的 `_ray_get_timeout` |
| `enable_continous_work` | 请求级路由而非批切分：list 参数按请求逐个发给最闲的副本（结果按调用方顺序返回），非 list 调用算一个请求。副本是 pool 的 ACTIVE 成员，正在下线或已死的副本会把请求重投到别处。配 `lazy_collect=True` 返回 `concurrent.futures.Future`（local 模式也一样，跑在实例线程池上）。要求类声明 `max_concurrency > 1`。重投是 at-least-once，方法必须容忍同一请求被调用两次 |
| `sticky_key` | 会话亲和：同 key 的调用钉在同一副本。值是 `'param.field.path'` 字符串（从绑定参数上读）或 `(args, kwargs) -> key` 的 callable。绑定存在调用方进程（LRU + 空闲过期），副本消失后重新绑定。必须与 `enable_continous_work=True` 同用 |
| `stash` | 返回值中保持引用形态、不在调用方物化的通道：混合返回（轻 + 重）里轻的那半由调用方读，重的那半留着引用传给下一次远程调用。元组通道按位置、dict 通道按键、list 通道逐元素提升；`True` 把整个返回值作为一个通道（裸 list 负载逐元素传递的场景），`False` / `None` 不 stash。声明在 `__iter__` 上时作用于 `__next__` 产出的每个 batch |
| `offload_blocking` | 把 worker 方法体放到实例线程池而不是 actor 事件循环里跑，用于长时间阻塞的同步方法（如等传输的权重接收）。Ray 会把含 `async def` 的类变成 asyncio actor，同步方法默认跑在事件循环上，阻塞体会独占该循环，同组的其他调用（如权重同步 `finally` 里的 `resume_generation`）永远排队。只改 ray 远程路径，local 模式不变 |

`collect` 的取值：

| 值 | 含义 |
|---|---|
| `'none'`（默认） | 原样返回 |
| `'flatten'` | 把各 worker 的结果拉平成一个 list，模仿单 worker 的返回结构 |
| `'mean'` | 各 worker 结果取均值 |
| `'first'` | 只返回第一个 worker 的结果（各 worker 都执行、输出相同的场景，如取长度） |
| `'last_pp_first'` | 返回最后一个 pipeline stage 的结果 |
| `'tensor_dict'` | 合并各 worker 的输出 dict（模型 forward 输出） |
| `'dp_flatten'` | 先按数据 rank 去重各 worker 的 list，再拉平 |
| callable | 自定义收集，签名 `(result, device_mesh=...)` |

各 worker 返回元组时（`'none'` 除外）按位置逐元素分别收集，返回每个位置收集结果组成的列表；`'mean'` 遇到 dict 时按键求均值（无法求均值的键原样保留列表）；`'none'` 在只有一个 worker 时解包成该 worker 的返回值，保证 local 与 ray 部署的返回类型一致。

自定义分发与收集的签名：

```python
def _dispatcher(length, i, args, kwargs, device_mesh):
    # length 是 worker 数量，i 是当前 rank，device_mesh 隶属目标组件
    return _args_rank, _kwargs_rank

def _collect(all_results, device_mesh):
    return ...
```

> 副本生命周期（健康检查、`add_workers` / `remove_workers`、压力）由 infra 挂在 pool 类上，组件类体里不写扩缩逻辑；组件也不 import ray、不操作 worker pool 或路由。
