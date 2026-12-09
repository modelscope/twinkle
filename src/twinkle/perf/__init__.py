# Copyright (c) ModelScope Contributors. All rights reserved.
"""Perf primitives are process-local with no twinkle/swift business or Ray imports.

The recorder and profiler are disabled/no-op by default; the counter registry is always live.
"""

from .control import Perf
from .counters import CounterRegistry, default_counters
from .module_profiler import ModuleProfiler, activation_stats, build_module_profiler, param_stats
from .recorder import TimeRecorder, default_recorder, disable_perf, enable_perf, span, timed
from .stats import describe_shape, memory_stats, primary_tensor, tensor_moments, tensor_numel
from .timeline import chrome_trace, dag_report

__all__ = [
    'Perf',
    'TimeRecorder',
    'default_recorder',
    'timed',
    'span',
    'enable_perf',
    'disable_perf',
    'CounterRegistry',
    'default_counters',
    'ModuleProfiler',
    'activation_stats',
    'param_stats',
    'build_module_profiler',
    'chrome_trace',
    'dag_report',
    'primary_tensor',
    'tensor_moments',
    'tensor_numel',
    'describe_shape',
    'memory_stats',
]
