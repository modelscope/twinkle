# Copyright (c) ModelScope Contributors. All rights reserved.
"""Process-local Megatron bootstrap. Keep this module importable before MCore and the bridge."""
import importlib
import importlib.util
import sys
from threading import RLock

from twinkle import Platform
from twinkle.utils import get_logger
from twinkle.utils.platforms import _megatron_hook

logger = get_logger()

_lock = RLock()
_active = False
_failed = False


def _load_ma():
    importlib.import_module('megatron_adaptor')

    from twinkle.patch.megatron_moe_npu import patch_megatron_moe
    from twinkle.patch.megatron_norm_npu import patch_megatron_norm
    from twinkle.patch.megatron_optimizer_npu import patch_megatron_optimizer

    patch_megatron_optimizer()
    patch_megatron_norm()
    patch_megatron_moe()


def initialize_megatron_adaptor() -> None:
    """Install the Ascend patches exactly once, before any consumer imports MCore."""
    global _active, _failed
    if Platform.device_prefix() != 'npu':
        return
    with _lock:
        if _active:
            return
        if _failed:
            raise RuntimeError('Megatron adaptor initialization failed. Restart the process before retrying.')
        if importlib.util.find_spec('megatron_adaptor') is None:
            raise ImportError('Install MegatronAdaptor (megatron_adaptor) matching your MCore version for Ascend.')
        # MA auto-imports an installed MindSpeed, which would apply two sets of patches.
        if importlib.util.find_spec('mindspeed') is not None:
            raise RuntimeError('Use a standalone MegatronAdaptor environment without MindSpeed.')
        if ('megatron.core' in sys.modules or 'mcore_bridge' in sys.modules) and 'megatron_adaptor' not in sys.modules:
            raise RuntimeError('Initialize the Megatron adaptor before importing megatron.core or mcore_bridge.')
        try:
            _megatron_hook._state.loading = True
            _load_ma()
        except Exception:
            _failed = True
            raise
        finally:
            _megatron_hook._state.loading = False
        _active = True
        _megatron_hook.uninstall()
        logger.info('Initialized MegatronAdaptor on Ascend.')


def finalize_megatron_npu_patches() -> None:
    """Bind native FLA operators after the bridge has loaded its consumers."""
    if Platform.device_prefix() == 'npu':
        from twinkle.patch.megatron_gdn_npu import patch_megatron_gdn

        patch_megatron_gdn()
