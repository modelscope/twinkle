# Copyright (c) ModelScope Contributors. All rights reserved.
import sys

# The starlette State / pydantic MockValSer unpickle guards must run at import time --
# before _LazyModule replaces this package -- so the Ray Serve controller and replica
# processes that cloudpickle-rehydrate the gateway app in their own interpreter can
# never observe the unguarded __getattr__ implementations. A failure of the compat
# module itself surfaces here by design instead of being swallowed.
from twinkle._lazy_module import _LazyModule
from . import _compat_pickle  # noqa: F401  (applies the guards on import)

sys.modules[__name__] = _LazyModule(
    __name__,
    __file__, {
        'launcher.server_launcher': ['ServerLauncher', 'launch_server'],
        'version': ['__version__']
    },
    module_spec=__spec__)
sys.modules[__name__].__all__ = ['ServerLauncher', 'launch_server']
