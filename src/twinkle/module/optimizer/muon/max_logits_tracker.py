# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import math
import torch
import torch.nn.functional as F
from contextlib import suppress
from typing import Optional

from twinkle.utils import get_logger

logger = get_logger()


class MaxLogitsTracker:
    """The largest attention logit seen since the last read, for QK-Clip to scale against.

    QK-Clip needs a quantity the training loop never produces: the peak pre-softmax attention score.
    Attention implementations do not report it, and there is no argument to ask for it, so it is taken
    by wrapping the functions that compute it. The wrapping is global and permanent once installed,
    which is why :class:`MuonClip` only installs it when QK-Clip is actually on.

    What gets recorded depends on the attention implementation:

    - Eager attention reaches ``softmax`` with the scores themselves, so the value is exact.
    - SDPA and FlashAttention keep the scores internal, so only a bound is available:
      ``max(qk^T * scale) <= max||q|| * max||k|| * scale``. QK-Clip then triggers earlier than it
      strictly needs to, which errs toward clipping rather than toward missing a spike.

    FlashAttention is wrapped at every entry that takes ``(q, k, v)``: the dense
    ``flash_attn_func`` and the varlen / packed ``flash_attn_varlen_func`` /
    ``_flash_attn_forward``. An attention kernel outside these entry points (Transformer Engine,
    a platform's fused attention) records nothing; :class:`MuonClip` says so instead of
    clipping silently never.

    One scalar covers the whole step -- not per layer, not per head -- because that is what the clip
    decision uses.

    The maximum is kept as a device tensor rather than a Python float: reading it per call would
    synchronise the device on every attention layer of every step, and the only consumer is
    ``step()``, once.
    """

    _max_logits: Optional[torch.Tensor] = None
    _installed = False

    _orig_torch_softmax = None
    _orig_F_softmax = None
    _orig_sdpa = None
    _orig_flash_attn_func = None
    _orig_flash: dict = {}

    @classmethod
    def _update(cls, value: torch.Tensor) -> None:
        value = value.detach().float().reshape(())
        if cls._max_logits is None:
            cls._max_logits = value
        else:
            cls._max_logits = torch.maximum(cls._max_logits, value.to(cls._max_logits.device))

    @classmethod
    def consume(cls) -> Optional[torch.Tensor]:
        """The maximum since the last call, and start over. ``None`` if nothing was recorded."""
        value, cls._max_logits = cls._max_logits, None
        return value

    @classmethod
    def install(cls) -> None:
        """Wrap the attention entry points. Idempotent; there is no matching uninstall."""
        if cls._installed:
            return
        cls._installed = True
        cls._install_softmax()
        cls._install_sdpa()
        cls._install_flash_attn()

    @classmethod
    def _install_softmax(cls) -> None:
        cls._orig_torch_softmax = torch.softmax
        cls._orig_F_softmax = F.softmax

        def capture(x, dim):
            # Attention scores are 4-D ([B, H, Lq, Lk]) and reduced along the last axis. Anything else
            # is some other softmax in the model and must not be mistaken for an attention score.
            if not isinstance(x, torch.Tensor) or x.dim() != 4:
                return
            if dim is None or dim not in (-1, x.dim() - 1):
                return
            with suppress(Exception):
                cls._update(x.amax())

        def torch_softmax(x, dim=None, dtype=None):
            with suppress(Exception):
                capture(x, dim)
            return cls._orig_torch_softmax(x, dim=dim, dtype=dtype)

        def f_softmax(x, dim=None, _stacklevel=3, dtype=None):
            with suppress(Exception):
                capture(x, dim)
            return cls._orig_F_softmax(x, dim=dim, _stacklevel=_stacklevel, dtype=dtype)

        torch.softmax = torch_softmax
        F.softmax = f_softmax

    @classmethod
    def _install_sdpa(cls) -> None:
        if not hasattr(F, 'scaled_dot_product_attention'):
            return
        cls._orig_sdpa = F.scaled_dot_product_attention

        def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            with suppress(Exception):
                cls._update(cls._logit_bound(query, key, scale))
            return cls._orig_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa)

        F.scaled_dot_product_attention = sdpa

    #: Every FlashAttention entry that starts with ``(q, k, v)``: dense, varlen, the shared
    #: forward. Wrapping only the dense one left every packed / varlen sequence unrecorded.
    # ``flash_attn_varlen_func`` / ``_flash_attn_varlen_forward`` are FA2's names of the varlen
    # entries. FA3 never exported ``_flash_attn_varlen_func``; it routes varlen through
    # ``flash_attn_varlen_func`` and the unified ``_flash_attn_forward``.
    _FLASH_ENTRIES = ('flash_attn_func', 'flash_attn_varlen_func', '_flash_attn_forward',
                      '_flash_attn_varlen_forward')

    @classmethod
    def _install_flash_attn(cls) -> None:
        import sys

        # The package re-exports the interface's functions; a caller may hold either module's
        # attribute at call time, so both are wrapped. FA3 ships as the top-level
        # ``flash_attn_interface`` module instead, which the CP zigzag ring imports its unified op
        # from, so that namespace is wrapped too. A name already imported into another
        # module's namespace before ``install`` keeps the original function object.
        for module_name in ('flash_attn', 'flash_attn.flash_attn_interface', 'flash_attn_interface'):
            module = sys.modules.get(module_name)
            if module is None:
                try:
                    module = importlib.import_module(module_name)
                except Exception:  # noqa: BLE001  -- flash-attn is optional
                    continue
            for name in cls._FLASH_ENTRIES:
                original = getattr(module, name, None)
                # Each namespace gets its OWN wrapper around the same original: marking the
                # original instead would skip whichever namespace comes second.
                if original is None or getattr(original, '_max_logits_wrapped', False):
                    continue
                cls._orig_flash[name] = original
                wrapper = cls._wrap_flash(original)
                wrapper._max_logits_wrapped = True
                setattr(module, name, wrapper)
        cls._orig_flash_attn_func = cls._orig_flash.get('flash_attn_func')

    @classmethod
    def _wrap_flash(cls, original):
        def flash_attn(q, k, v, *args, **kwargs):
            with suppress(Exception):
                # ``softmax_scale`` is read by keyword only; a positional one falls back to the
                # entry's own default (1 / sqrt(d)), which is what the bound assumes then.
                cls._update(cls._logit_bound(q, k, kwargs.get('softmax_scale')))
            return original(q, k, v, *args, **kwargs)

        return flash_attn

    @staticmethod
    def _logit_bound(query: torch.Tensor, key: torch.Tensor, scale: Optional[float]) -> torch.Tensor:
        """``max||q|| * max||k|| * scale``: what a fused attention allows knowing about its logits."""
        q_norm = query.detach().float().norm(p=2, dim=-1).amax()
        k_norm = key.detach().float().norm(p=2, dim=-1).amax()
        if scale is None:
            scale = 1.0 / math.sqrt(float(query.size(-1)))
        return q_norm * k_norm * float(scale)
