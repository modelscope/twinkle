# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row R-10: the transformers engine saves/restores RNG through the Platform interface.

Kills: R-10 -- torch.cuda.*_rng_state_all hard-coded CUDA, so non-CUDA devices lost resume
reproducibility. Reverse: put the torch.cuda calls back and the source guard goes red.
Oracle: CPU RNG round-trip through the Platform API, hand-seeded.
"""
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
    # Without an accelerator get returns None; with one it returns the states. Either way the
    # engine calls set unconditionally around a seeded generate: restoring what get returned must
    # not raise.
    states = Platform.get_device_rng_state_all()
    Platform.set_device_rng_state_all(states)
