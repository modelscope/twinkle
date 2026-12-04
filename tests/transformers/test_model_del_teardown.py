# Copyright (c) ModelScope Contributors. All rights reserved.
"""P5: ``TransformersModel.__del__`` must survive interpreter shutdown.

At shutdown the hub module's globals are torn down (``_futures`` becomes None) while models are
still being collected; ``HubOperation.wait_for``'s ``list(_futures)`` then raised
``TypeError: 'NoneType' object is not iterable`` from the destructor (teardown noise after a
healthy run). The destructor must skip the wait ONLY in that torn-down state -- during normal
operation the wait still runs and genuine errors still propagate.
"""

from concurrent.futures import Future

import torch

import twinkle.hub.hub as hub_module
import twinkle.model.transformers.transformers as transformers_module
from twinkle.model.transformers.transformers import TransformersModel


def _shell():
    shell = TransformersModel.__new__(TransformersModel)
    torch.nn.Module.__init__(shell)  # nn.Module.__setattr__ needs the module bookkeeping
    return shell


def test_del_waits_for_pending_pushes_in_normal_operation(monkeypatch):
    """The wait is NOT swallowed while the hub state is alive: a pending push is waited and popped."""
    futures = {}
    monkeypatch.setattr(hub_module, "_futures", futures)
    done = Future()
    done.set_result("commit-id")
    futures["ms://some/repo"] = done
    shell = _shell()
    shell.__del__()
    assert "ms://some/repo" not in futures  # wait_for ran and popped the waited push


def test_del_survives_torn_down_hub_state(monkeypatch):
    """``_futures is None`` (module globals cleared at shutdown): no TypeError from the destructor."""
    monkeypatch.setattr(hub_module, "_futures", None)
    shell = _shell()
    shell.__del__()  # must not raise


def test_del_survives_torn_down_model_module_globals(monkeypatch):
    """The transformers module's own ``HubOperation`` global cleared at shutdown: still no raise."""
    monkeypatch.setattr(transformers_module, "HubOperation", None)
    shell = _shell()
    shell.__del__()  # must not raise
