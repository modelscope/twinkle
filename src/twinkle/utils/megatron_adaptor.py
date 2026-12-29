# Copyright (c) ModelScope Contributors. All rights reserved.
"""Process-local Megatron bootstrap. Keep this module importable before MCore and the bridge."""
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from threading import RLock
from typing import Literal, Optional

from twinkle import Platform
from twinkle.utils import get_logger

logger = get_logger()


@dataclass(frozen=True)
class MegatronAdaptorConfig:
    provider: Literal['auto', 'none', 'ma', 'mindspeed'] = 'auto'
    gdn_backend: Literal['auto', 'torch'] = 'auto'

    def __post_init__(self):
        if self.provider not in ('auto', 'none', 'ma', 'mindspeed'):
            raise ValueError('megatron_adaptor_config.provider must be auto, none, ma or mindspeed.')
        if self.gdn_backend not in ('auto', 'torch'):
            raise ValueError('megatron_adaptor_config.gdn_backend must be auto or torch.')
        if self.gdn_backend == 'torch' and self.provider not in ('auto', 'ma'):
            raise ValueError('gdn_backend=torch requires MegatronAdaptor (ma).')

    @classmethod
    def parse(cls, config):
        if config is None:
            return cls()
        if not isinstance(config, dict) or config.keys() - {'provider', 'gdn_backend'}:
            raise ValueError('megatron_adaptor_config expects an object with provider and optional gdn_backend.')
        return cls(**config)

    def resolve(self):
        provider = self.provider
        npu = Platform.device_prefix() == 'npu'
        if provider == 'auto':
            provider = 'none'
            if npu:
                provider = 'ma' if importlib.util.find_spec('megatron_adaptor') is not None else 'mindspeed'
        if provider != 'none' and not npu:
            raise ValueError(f'Megatron adaptor {provider} requires an NPU.')
        return MegatronAdaptorConfig(provider, self.gdn_backend)


_lock = RLock()
_active: Optional[MegatronAdaptorConfig] = None
_failed = False


def _load_ma():
    importlib.import_module('megatron_adaptor')

    from twinkle.patch.megatron_moe_npu import patch_megatron_moe
    from twinkle.patch.megatron_norm_npu import patch_megatron_norm
    from twinkle.patch.megatron_optimizer_npu import patch_megatron_optimizer

    patch_megatron_optimizer()
    patch_megatron_norm()
    patch_megatron_moe()


def initialize_megatron_adaptor(config=None) -> MegatronAdaptorConfig:
    """Select once per process. A later call without options inherits the active provider."""
    global _active, _failed
    with _lock:
        if _failed:
            raise RuntimeError('Megatron adaptor initialization failed. Restart the process before retrying.')
        if config is None and _active is not None:
            return _active
        requested = MegatronAdaptorConfig.parse(config)
        selected = requested.resolve()
        if _active is not None:
            if _active != selected:
                raise RuntimeError(f'Cannot switch Megatron adaptor from {_active} to {selected} in one process.')
            return _active
        if selected.provider != 'none':
            module = 'megatron_adaptor' if selected.provider == 'ma' else 'mindspeed'
            if importlib.util.find_spec(module) is None:
                if requested.provider == 'auto':
                    raise ImportError('Megatron NPU training needs megatron_adaptor or legacy mindspeed. '
                                      'Use provider=none only for an externally adapted runtime.')
                raise ImportError(f'Missing {module} for Megatron NPU training. Install the selected adaptor.')
            # MA itself imports MindSpeed when installed. Do not silently combine both patch stacks.
            if selected.provider == 'ma' and importlib.util.find_spec('mindspeed') is not None:
                raise RuntimeError('MegatronAdaptor also imports installed MindSpeed. Use a clean MA environment '
                                   'or select provider=mindspeed explicitly.')
            entry = 'megatron_adaptor' if selected.provider == 'ma' else 'mindspeed.megatron_adaptor'
            if 'megatron.core' in sys.modules and entry not in sys.modules:
                raise RuntimeError('Initialize the Megatron adaptor before importing megatron.core or mcore_bridge.')
            try:
                if selected.provider == 'ma':
                    _load_ma()
                else:
                    importlib.import_module('mindspeed.megatron_adaptor')
            except Exception:
                _failed = True
                raise
        _active = selected
        logger.info(f'Megatron adaptor: {selected.provider}, GDN preference: {selected.gdn_backend}')
        return selected


def finalize_megatron_npu_patches() -> None:
    """Refresh GDN fallback aliases after the bridge has loaded its consumers."""
    config = initialize_megatron_adaptor()
    if config.provider == 'ma':
        from twinkle.patch.megatron_gdn_npu import patch_megatron_gdn

        patch_megatron_gdn(native_gdn=config.gdn_backend == 'torch')
