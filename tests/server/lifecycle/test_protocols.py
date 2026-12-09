# Copyright (c) ModelScope Contributors. All rights reserved.
"""run_submit must stay a free function: a decorator form deepens the route graph and can
hit the CPython C-stack recursion limit in serve.ingress's cloudpickle phase.
"""
import inspect

from twinkle_server.lifecycle.protocols import DataParallelDeployment, QueuedDeployment
from twinkle_server.lifecycle.submit import input_metrics, run_submit


def test_run_submit_is_a_free_function():
    assert inspect.isfunction(run_submit)
    assert inspect.iscoroutinefunction(run_submit)
    assert inspect.isfunction(input_metrics)


def test_host_protocols_are_two_layers():
    # DataParallelDeployment is the strictly stronger contract (adds data_world_size).
    # (``issubclass`` is avoided: runtime_checkable Protocols with data members raise.)
    assert QueuedDeployment in DataParallelDeployment.__mro__
    assert hasattr(DataParallelDeployment, 'data_world_size')
    assert not hasattr(QueuedDeployment, 'data_world_size')
