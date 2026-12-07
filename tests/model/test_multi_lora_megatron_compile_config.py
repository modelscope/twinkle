# Copyright (c) ModelScope Contributors. All rights reserved.

"""``_pin_dynamo_static_defaults`` must set torch._dynamo knobs as PROCESS-GLOBAL defaults:
per-context overrides are invisible to other threads/contexts. No GPU needed.
"""

import contextvars
import threading

import torch._dynamo as dynamo

from twinkle.model.megatron.multi_lora_megatron import _pin_dynamo_static_defaults


def _defaults():
    e = dynamo.config._config
    return (
        e["automatic_dynamic_shapes"].default,
        e["recompile_limit"].default,
        e["accumulated_recompile_limit"].default,
    )


def _restore(prior):
    e = dynamo.config._config
    (e["automatic_dynamic_shapes"].default, e["recompile_limit"].default, e["accumulated_recompile_limit"].default) = (
        prior
    )


def test_pins_static_defaults_visible_in_every_context():
    prior = _defaults()
    try:
        _pin_dynamo_static_defaults()
        ads, rl, arl = _defaults()
        assert ads is False and rl >= 256 and arl >= 1024
        seen = {}

        def read(tag):
            seen[tag] = (
                dynamo.config.recompile_limit,
                dynamo.config.automatic_dynamic_shapes,
                dynamo.config.accumulated_recompile_limit,
            )

        t = threading.Thread(target=read, args=("thread",))
        t.start()
        t.join()
        contextvars.Context().run(read, "freshctx")
        # the process-global default is read in a fresh thread AND a fresh context
        assert seen["thread"] == (256, False, 1024)
        assert seen["freshctx"] == (256, False, 1024)
    finally:
        _restore(prior)


def test_pin_is_idempotent_and_does_not_lower_existing():
    prior = _defaults()
    try:
        e = dynamo.config._config
        e["recompile_limit"].default = 512
        _pin_dynamo_static_defaults()
        assert e["recompile_limit"].default == 512  # max(), never lowered
        assert e["accumulated_recompile_limit"].default >= 1024
    finally:
        _restore(prior)


def test_contrast_contextvar_override_is_lost_across_thread():
    # A per-context override is invisible in a fresh thread, unlike the process-global
    # default the pin sets.
    prior = _defaults()
    prior_override = dynamo.config.recompile_limit
    try:
        _restore((True, 8, 256))  # ensure default is the torch default 8
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 256)  # override here
        seen = {}

        def read():
            seen["rl"] = dynamo.config.recompile_limit

        t = threading.Thread(target=read)
        t.start()
        t.join()
        assert seen["rl"] == 8  # override lost across the thread boundary -> reads default
    finally:
        dynamo.config.recompile_limit = prior_override
        _restore(prior)


# torch < 2.9 has no ``config._config``; the pin must guard with hasattr and write the plain
# module attributes there (a fake config without ``_config`` exercises that branch).


def test_pin_writes_plain_attributes_when_config_has_no_private_config(monkeypatch):
    import types

    import torch._dynamo

    fake = types.SimpleNamespace(
        automatic_dynamic_shapes=True, cache_size_limit=8, accumulated_cache_size_limit=256
    )
    assert not hasattr(fake, "_config")  # the torch<2.9 shape
    monkeypatch.setattr(torch._dynamo, "config", fake)
    _pin_dynamo_static_defaults()  # must not raise without _config
    assert fake.automatic_dynamic_shapes is False
    assert fake.cache_size_limit == 256
    assert fake.accumulated_cache_size_limit == 1024


def test_pin_plain_attribute_branch_never_lowers_existing(monkeypatch):
    import types

    import torch._dynamo

    fake = types.SimpleNamespace(
        automatic_dynamic_shapes=True, cache_size_limit=512, accumulated_cache_size_limit=4096
    )
    monkeypatch.setattr(torch._dynamo, "config", fake)
    _pin_dynamo_static_defaults()
    assert fake.cache_size_limit == 512  # max(), never lowered
    assert fake.accumulated_cache_size_limit == 4096
    assert fake.automatic_dynamic_shapes is False
