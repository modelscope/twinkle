# Copyright (c) ModelScope Contributors. All rights reserved.
"""Test tiering: unmarked tests must run on CPU; ``accel`` needs accelerators; ``slow`` is daily-only."""
import ctypes
import importlib.util
import os

import pytest

#: Optional SDKs a test declares with ``@pytest.mark.requires_<name>`` (registered in pyproject.toml).
REQUIREMENTS = {'requires_tinker': ('tinker', )}


def _preload_pip_cudnn():
    """Pin cuDNN symbol resolution to the pip wheel before Transformer Engine loads.

    With both a system cuDNN and torch's pip nvidia-cudnn present, cuDNN can dlopen sublibraries
    across the two installations and fail; loading the pip main and every sublibrary RTLD_GLOBAL
    first keeps all later resolutions on one consistent family. No-op where the pip wheel is absent.
    """
    try:
        spec = importlib.util.find_spec('nvidia.cudnn')
    except ModuleNotFoundError:
        return
    if spec is None or not spec.submodule_search_locations:
        return
    libdir = os.path.join(spec.submodule_search_locations[0], 'lib')
    main = os.path.join(libdir, 'libcudnn.so.9')
    if not os.path.exists(main):
        return
    try:
        ctypes.CDLL(main, mode=ctypes.RTLD_GLOBAL)
        for name in sorted(os.listdir(libdir)):
            if name.startswith('libcudnn_') and name.endswith('.so.9'):
                ctypes.CDLL(os.path.join(libdir, name), mode=ctypes.RTLD_GLOBAL)
    except OSError as e:
        # Preloading is best-effort: an unresolvable wheel must not break collection for the suite.
        import warnings
        warnings.warn(f'pip cuDNN preload skipped ({e}); default symbol resolution applies.', stacklevel=2)


_preload_pip_cudnn()


@pytest.fixture(autouse=True)
def _reset_accelerate_singletons():
    """Clear accelerate's process-global state between tests.

    AcceleratorState/PartialState are singletons keyed on the FIRST setting that built them, so
    tests asking for different settings must reset between runs; reset_partial_state=True also
    clears PartialState (device/distributed), which AcceleratorState._reset_state alone leaves behind.
    """
    yield
    try:
        from accelerate.state import AcceleratorState
        AcceleratorState._reset_state(reset_partial_state=True)
    except Exception:  # noqa: BLE001 -- teardown is best-effort
        pass

#: Tests of the archived pipelineTQ surface: they import modules that moved into
#: async_rl/legacy/ and would break collection for the whole suite. Skip them at collection.
collect_ignore_glob = ['twinkle_agentic/legacy/*']


class Accelerators:
    """The box's accelerators, whichever backend it has."""

    @staticmethod
    def count() -> int:
        try:
            import torch
        except ImportError:
            return 0
        if torch.cuda.is_available():
            return torch.cuda.device_count()
        npu = getattr(torch, 'npu', None)
        return npu.device_count() if npu is not None and npu.is_available() else 0

    @staticmethod
    def backend() -> str | None:
        """The communicator backend this box collectives over, or None if undetectable.

        Device count alone is not enough: Kunlunxin mounts BKCL under torch's ``cuda`` namespace,
        so only the platform's own answer separates an XPU box from a CUDA one.
        """
        try:
            from twinkle.comm import default_backend
            return default_backend()
        except Exception:  # noqa: BLE001 -- an undetectable platform must not break collection
            return None


def pytest_collection_modifyitems(config, items):
    """Skip -- never fail -- tests this box cannot run.

    ``accel(n)`` asks for n accelerators; ``accel(n, backend='nccl')`` additionally asks for a
    box whose collectives go through that backend.
    """
    available = Accelerators.count()
    box_backend = Accelerators.backend()
    for item in items:
        marker = item.get_closest_marker('accel')
        if marker is None:
            continue
        needed = marker.args[0] if marker.args else 1
        if available < needed:
            item.add_marker(pytest.mark.skip(reason=f'needs {needed} accelerator(s), found {available}'))
            continue
        wanted = marker.kwargs.get('backend')
        if wanted is not None and wanted != box_backend:
            item.add_marker(pytest.mark.skip(reason=f'needs a {wanted} box, this one collectives over '
                                             f'{box_backend!r}'))
        for marker_name, modules in REQUIREMENTS.items():
            if item.get_closest_marker(marker_name) is None:
                continue
            missing = [module for module in modules if not _importable(module)]
            if missing:
                item.add_marker(pytest.mark.skip(reason=f'needs {"/".join(missing)}, which is not installed'))


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # a broken install also counts as absent
        return False
