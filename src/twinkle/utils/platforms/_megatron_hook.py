# Copyright (c) ModelScope Contributors. All rights reserved.
"""Defer Ascend initialization until a consumer actually imports the Megatron runtime."""
import sys
from importlib.machinery import PathFinder
from threading import local

_state = local()


class _MegatronLoader:

    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        # find_spec is also used for availability probes. Only a real import reaches this
        # point, before importlib has placed a partially initialized module in sys.modules.
        from twinkle.utils.megatron_adaptor import initialize_megatron_adaptor

        initialize_megatron_adaptor()
        self.loaded = sys.modules.get(spec.name)
        if self.loaded is not None:
            # MA imported this very module while applying its patches. Reuse its classes
            # and enums, otherwise identity comparisons inside MCore silently fail.
            self.original_spec = self.loaded.__spec__
            return self.loaded
        return self.loader.create_module(spec)

    def exec_module(self, module):
        if self.loaded is not None:
            module.__spec__ = self.original_spec
            return
        module.__spec__.loader = module.__loader__ = self.loader
        self.loader.exec_module(module)


class _MegatronFinder:

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname not in ('megatron.core', 'mcore_bridge') or target is not None:
            return None
        if getattr(_state, 'loading', False) or 'megatron_adaptor' in sys.modules:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _MegatronLoader(spec.loader)
            return spec
        return None


def install():
    if _MegatronFinder not in sys.meta_path and 'megatron_adaptor' not in sys.modules:
        sys.meta_path.insert(sys.meta_path.index(PathFinder), _MegatronFinder)


def uninstall():
    if _MegatronFinder in sys.meta_path:
        sys.meta_path.remove(_MegatronFinder)
