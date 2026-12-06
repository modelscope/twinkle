# Copyright (c) ModelScope Contributors. All rights reserved.
"""TransformersSampler must declare the sample_stream_to_queue bridge that /twinkle/sample_stream calls."""

from __future__ import annotations

from twinkle_server.sampler import app as sampler_app

from twinkle.sampler import TransformersSampler


def test_torch_selector_constructs_transformers_sampler(monkeypatch):
    built = {}

    class Stub:
        def __init__(self, **kw):
            built.update(kw)

    import twinkle.sampler

    monkeypatch.setattr(twinkle.sampler, "TransformersSampler", Stub)
    out = sampler_app._make_torch_sampler({"model_id": "mid", "engine_args": {"dtype": "auto"}})
    assert isinstance(out, Stub)
    assert built == {"model_id": "mid", "engine_args": {"dtype": "auto"}}


def test_sampler_declares_the_streaming_actor_bridge():
    # The exact method name the sample_stream handler calls on the actor handle.
    assert callable(getattr(TransformersSampler, "sample_stream_to_queue", None))


def test_bridge_delegates_to_shared_stream_to_queue(monkeypatch):
    recorded = {}

    def fake_stream_to_queue(sampler, queue, inputs, sampling_params=None, adapter_name="", adapter_path=None):
        recorded.update(
            sampler=sampler,
            queue=queue,
            inputs=inputs,
            sampling_params=sampling_params,
            adapter_name=adapter_name,
            adapter_path=adapter_path,
        )

    import twinkle.utils.streaming as streaming

    monkeypatch.setattr(streaming, "stream_to_queue", fake_stream_to_queue)
    dummy_self = object()
    queue, inputs, params = object(), [{"messages": []}], {"max_tokens": 8}
    TransformersSampler.sample_stream_to_queue(dummy_self, queue, inputs, params, "adapter-1", "/some/path")
    assert recorded == {
        "sampler": dummy_self,
        "queue": queue,
        "inputs": inputs,
        "sampling_params": params,
        "adapter_name": "adapter-1",
        "adapter_path": "/some/path",
    }


def test_other_backend_builders_unchanged():
    # The torch seam constructs the sampler directly; vllm/sglang/mock keep their constructors.
    import inspect

    for name in ("_make_vllm_sampler", "_make_sglang_sampler", "_make_mock_sampler"):
        src = inspect.getsource(getattr(sampler_app, name))
        assert "TransformersSampler" not in src
