# Perf

`twinkle.perf` 提供训练各阶段与模块级的耗时统计，由三部分组成：

- `TimeRecorder`：按名字聚合 span 的墙钟耗时，嵌套成调用树；`@timed` 装饰器与 `with span('name')` 块同步、异步函数都可用，纯 Python，可包任意可调用对象。
- `ModuleProfiler`：按步数门控的 forward hook profiler，对选中模块的一次 forward 采集 activation / 参数统计。
- `twinkle.perf.timeline`：把 `TimeRecorder.trace_events` 转为 Chrome Trace 或文本 DAG / 泳道报告，用于离线分析。

recorder 与 profiler 默认关闭，import 不改变任何行为。`Perf` 是进程级的统一开关，由一次 `Perf.initialize` 驱动。

## 环境变量

| 变量 | 含义 |
|---|---|
| `TWINKLE_PERF` | 设为 `1` 开启各 rank 的计时；`Perf.initialize(actors)` 不传 `enabled` 时读该变量 |
| `TWINKLE_PERF_SPEC` | module profiler 的 JSON 配置，例如 `'{"every_n_steps": 20, "collectors": ["activation", "param"]}'`，原样转发给 `build_module_profiler` |
| `TWINKLE_PERF_EVERY_N` | 只设该变量时按此步数间隔开启 profiler，hook 全部模块 |

profiler 与计时是两个独立开关：forward hook 会强制设备同步，开销高于计时装饰器，不传 spec 则不开启。

## 全局开关与采集

```python
from twinkle.perf import Perf

# 注册 actor 并开启；actors 为 {label: handle}、单个 handle 或 handle 列表（按类名打标签）
Perf.initialize({'trainer': model, 'sampler': sampler})

for step in range(max_steps):
    ...
    Perf.advance_step()                    # 推进一步
    metrics.update(Perf.collect_step_summary())  # 本窗口各 rank 合并后的 dict[str, float]
Perf.shutdown()
```

- `initialize(actors, *, enabled=None, profiler=None)`：`actors` 中的每个 handle 是 `@remote_class` actor，其注入的 `perf_on` 会到达全部 worker rank。对同一 actor 幂等，循环中每次 fit 开头调用不会重复注册。返回 perf 是否开启。`profiler` 的 `select` / `collectors` 必须是字符串，因为该 spec 要跨 Ray 边界。
- `advance_step()`：步进；`collect_step_summary()` 返回本窗口的合并指标，关闭时返回 `{}`。键以 `perf/stage/*`（计时与 bubble）和 `perf/module/*`（activation / 参数统计与 profiler 开销）命名，按 label 加前缀。
- `shutdown()`：关闭全部 actor 的 perf，移除 hook，清空注册表。

## 自定义计时

```python
from twinkle.perf import default_recorder, span, timed

@timed
def encode(batch): ...

with span('data'):
    rows = dataloader.next()

print(default_recorder.summary())        # {'wall_s', 'spans': {name: {count, total_s, mean_s, self_s}}, 'tree': [...]}
default_recorder.flat_summary()          # {'perf/<span>/<field>': float}，可直接并入 step 指标
```

`enable_perf()` / `disable_perf()` 在运行期切换 recorder；关闭时 span 与装饰器走空操作，不做计时也不分配对象。

## 累计计数

`CounterRegistry`（进程级实例 `default_counters`）与 recorder 互补：span 回答“某个窗口内时间花在哪个方法”，是按窗口聚合、可被关闭的；counter 回答“从启动到现在累计了多少”，始终生效、严格累加、永不重置。

```python
from twinkle.perf import default_counters as counters

counters.add('rows', 1)
with counters.time_span('train'):
    ...
mark = counters.snapshot()                 # 当前全部计数
# 一个窗口过去后
deltas = {k: v - mark[k] for k, v in counters.snapshot().items()}
```

`get(name)` 读单个计数，没喂过的名字读作 `0.0`。注册表是进程本地的，把 worker 侧计数汇总到 driver 属于传输层的事，不在本类内。

## 离线分析

```python
from twinkle.perf import chrome_trace, dag_report

events = default_recorder.trace_events()
report = dag_report(events)     # 泳道序列，站点间空档，自身耗时占比，瓶颈结论与 mermaid DAG
trace = chrome_trace(events)   # Chrome Trace 格式，可导入 chrome://tracing 或 Perfetto
```

## 性能基线：原生 MoE 路由重放

启用 `enable_return_routed_experts` 时，vLLM 为每个输入位置和每一层返回选中的专家编号。原生训练直接使用这份数组；只有通过 HTTP 返回时才需要转换成 JSON 列表。若在采样结果组装时就转换，调用方事后转回数组也无法收回逐元素遍历的开销。

下表是两张 Ascend A3 NPU 上的墙钟耗时（秒）。Qwen3-30B-A3B 使用完整 48 层、BF16 前向和 Q/V LoRA；每个种子重放同一批 64 局双轮工具调用轨迹。三个种子各更新 8 步，表中为每种实现 24 步的合计。开发分支基线为 `5922a215`。

| 路由的处理方式 | 样本组装 | 训练与参数更新 | 合计 |
| --- | ---: | ---: | ---: |
| 原版：组装时转为列表 | 71.72 | 133.67 | 205.39 |
| 对照：调用方收到列表后立即转回数组 | 71.23 | 131.55 | 202.78 |
| 优化后：原生路径保留数组 | 0.27 | 135.95 | 136.22 |

同一批轨迹从样本组装到参数更新的总耗时下降 33.7%，节省来自组装阶段，而非模型计算。三种实现每一步的损失、梯度范数和 LoRA 权重摘要均一致。计时包含首步编译，不含模型加载、独立采样或 HTTP 传输；此结果不代表持续在线训练的端到端吞吐。
