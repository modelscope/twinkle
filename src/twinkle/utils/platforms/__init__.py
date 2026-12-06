# Copyright (c) ModelScope Contributors. All rights reserved.

from .base import Platform
from .gpu import GPU
from .metax import Metax, is_metax_available
from .mps import MPS, is_mps_available
from .npu import (
                  HCCL_SOCKET_ENV_KEYS,
                  NPU,
                  ensure_hccl_socket_env,
                  ensure_npu_backend,
                  hccl_socket_env,
                  hccl_socket_env_scope,
)
from .xpu import XPU, ensure_bkcl_nonuniform_env, ensure_xpu_compat

# Must stay an import-time side effect: vLLM EngineCore subprocesses only import twinkle.utils
# and still need the platform fixups (e.g. XPU's torch.xpu stub) before probing hardware.
Platform.get_platform().bootstrap()
