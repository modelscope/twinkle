# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b T26: MaxLogitsTracker wraps EVERY flash entry that takes (q, k, v).

Wrapping only the dense ``flash_attn_func`` left every packed / varlen sequence unrecorded --
QK-Clip then silently never triggers on packed batches (the MuonClip no-measurement warning is
the only symptom). The real ``_install_flash_attn`` / ``_wrap_flash`` run against recording
originals installed into the flash_attn module namespaces (the CUDA kernel itself is the
boundary; it cannot run on CPU). The installed flash-attn build may not export every private
entry the product targets, so the test provides the full entry surface the map names --
exactly the fake flash module the H02 proposal describes. All three namespaces are wrapped (FA2
package, FA2 interface, FA3 top-level ``flash_attn_interface``), the
bound is recorded BEFORE the original is called, and the original receives args verbatim.
"""
from __future__ import annotations

import importlib
import math
import sys
import types

import torch

from twinkle.module.optimizer.muon.max_logits_tracker import MaxLogitsTracker

ENTRIES = ('flash_attn_func', 'flash_attn_varlen_func', '_flash_attn_forward', '_flash_attn_varlen_forward')
MODULES = ('flash_attn', 'flash_attn.flash_attn_interface', 'flash_attn_interface')


def _load_modules():
    modules = {}
    created = []
    for name in MODULES:
        try:
            modules[name] = importlib.import_module(name)
        except Exception:
            fake = types.ModuleType(name)
            sys.modules[name] = fake
            modules[name] = fake
            created.append(name)
    return modules, created


def test_varlen_and_packed_entries_record_the_bound_and_forward_verbatim():
    modules, created = _load_modules()
    saved = {name: {e: getattr(mod, e, None) for e in ENTRIES} for name, mod in modules.items()}
    saved_state = (dict(MaxLogitsTracker._orig_flash), MaxLogitsTracker._orig_flash_attn_func,
                   MaxLogitsTracker._max_logits)
    calls = []
    try:
        for name, mod in modules.items():
            for entry in ENTRIES:

                def recorder(*args, _entry=entry, _module=name, **kwargs):
                    calls.append((_module, _entry, args, kwargs))
                    return 'kernel-out'

                setattr(mod, entry, recorder)
        MaxLogitsTracker.consume()
        MaxLogitsTracker._install_flash_attn()

        q = torch.full((6, 2, 4), 3.0)
        k = torch.full((6, 2, 4), 4.0)
        v = torch.zeros(6, 2, 4)
        expected = 6.0 * 8.0 * (1.0 / math.sqrt(4.0))  # max||q|| * max||k|| / sqrt(d)

        interface = modules['flash_attn.flash_attn_interface']
        out = interface._flash_attn_varlen_forward(q, k, v, cu_seqlens_q=None, softmax_scale=0.5)
        assert out == 'kernel-out'
        bound = MaxLogitsTracker.consume()
        assert bound is not None, 'the varlen entry recorded nothing -- packed sequences are untracked'
        assert float(bound) == 6.0 * 8.0 * 0.5
        assert calls[-1][1] == '_flash_attn_varlen_forward'
        assert calls[-1][2] == (q, k, v)
        assert calls[-1][3] == {'cu_seqlens_q': None, 'softmax_scale': 0.5}

        # the shared forward entry is wrapped too, and the default scale falls back to 1/sqrt(d)
        interface._flash_attn_forward(q, k, v)
        assert float(MaxLogitsTracker.consume()) == expected
        assert calls[-1][1] == '_flash_attn_forward'

        # the package namespace's dense entry is wrapped as well (a caller may hold either)
        modules['flash_attn'].flash_attn_func(q, k, v)
        assert float(MaxLogitsTracker.consume()) == expected
        assert calls[-1][0] == 'flash_attn'

        # FA3 ships as the top-level ``flash_attn_interface`` module, not under ``flash_attn``;
        # its real varlen and unified forward entries record too (F16 FA3 row).
        fa3 = modules['flash_attn_interface']
        fa3.flash_attn_varlen_func(q, k, v, cu_seqlens_q=None, softmax_scale=0.5)
        assert float(MaxLogitsTracker.consume()) == 6.0 * 8.0 * 0.5
        assert calls[-1][0] == 'flash_attn_interface'
        fa3._flash_attn_forward(q, k, v)
        assert float(MaxLogitsTracker.consume()) == expected
        assert calls[-1][0] == 'flash_attn_interface'
    finally:
        for name, mod in modules.items():
            for entry in ENTRIES:
                original = saved[name][entry]
                if original is None:
                    if hasattr(mod, entry):
                        delattr(mod, entry)
                else:
                    setattr(mod, entry, original)
        for name in created:
            sys.modules.pop(name, None)
        (MaxLogitsTracker._orig_flash, MaxLogitsTracker._orig_flash_attn_func,
         MaxLogitsTracker._max_logits) = saved_state
        MaxLogitsTracker.consume()
