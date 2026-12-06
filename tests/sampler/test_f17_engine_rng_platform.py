# Copyright (c) ModelScope Contributors. All rights reserved.
"""The transformers engine must save/restore RNG through the Platform interface, not
hard-coded torch.cuda calls."""
import pathlib

from twinkle.utils.platforms import Platform

ENGINE = (pathlib.Path(__file__).resolve().parents[2] / 'src' / 'twinkle' / 'sampler' /
          'transformers_sampler' / 'transformers_engine.py')


def test_engine_source_has_no_hardcoded_cuda_rng_calls():
    source = ENGINE.read_text()
    assert 'torch.cuda.get_rng_state_all' not in source
    assert 'torch.cuda.set_rng_state_all' not in source
    assert 'Platform.get_device_rng_state_all' in source
    assert 'Platform.set_device_rng_state_all' in source


def test_platform_rng_is_a_safe_noop_without_an_accelerator():
    # get returns None without an accelerator; restoring what get returned must not raise
    # either way, since the engine calls set unconditionally around a seeded generate.
    states = Platform.get_device_rng_state_all()
    Platform.set_device_rng_state_all(states)
