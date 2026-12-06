# Copyright (c) ModelScope Contributors. All rights reserved.
import shutil
import sys

from .gpu import GPU


def is_metax_available() -> bool:
    """Detect Metax hardware via the ``mx-smi`` management CLI."""
    return shutil.which('mx-smi') is not None


def ensure_vllm_metax_patch() -> None:
    """Apply ``vllm_metax`` fixes once per process before vLLM engine use; no-op when the wheel is absent."""
    import importlib
    import importlib.util
    if importlib.util.find_spec('vllm_metax') is None:
        return
    if 'vllm_metax.patch' not in sys.modules:
        importlib.import_module('vllm_metax.patch')


class Metax(GPU):
    """Metax MACA GPU: inherits every CUDA-compat behavior from GPU."""

    @staticmethod
    def ensure_vllm_patch() -> None:
        ensure_vllm_metax_patch()
