# Copyright (c) ModelScope Contributors. All rights reserved.
import hashlib
import os
import re
import socket
import subprocess
from typing import Optional

from .gpu import GPU


def _get_xpu_bus_id_from_xpu_smi(device_id: int) -> Optional[str]:
    """Get XPU Bus-Id from `xpu-smi -q` output.
    """
    try:
        output = subprocess.check_output(
            ['xpu-smi', '-q'],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        )
    except Exception:
        return None

    pattern = re.compile(
        r'^XPU\s+(\d+).*?Bus Id\s*:\s*([0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])',
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(output):
        if int(match.group(1)) == device_id:
            return match.group(2).lower()
    return None


def _get_xpu_uuid_from_xpu_smi(device_id: int) -> Optional[str]:
    """Get XPU UUID from `xpu-smi -L` output.
    """
    try:
        output = subprocess.check_output(
            ['xpu-smi', '-L'],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        )
    except Exception:
        return None

    pattern = re.compile(r'^XPU\s+(\d+):\s+\S.*\(UUID:\s*(\S+)\)', re.MULTILINE)
    for match in pattern.finditer(output):
        if int(match.group(1)) == device_id:
            return match.group(2)
    return None


def ensure_xpu_compat() -> None:
    """Neutralize the native Intel-XPU stub shipped inside torch.
    """
    import torch

    xp = getattr(torch, 'xpu', None)
    if xp is None:
        return
    try:
        if xp.is_available():
            return  # a real (Intel) XPU runtime is present; nothing to stub
    except Exception:
        return
    if not getattr(xp.get_device_name, '_twinkle_xpu_stub', False):

        def _get_device_name(*args, **kwargs):  # noqa: E306
            return 'Kunlunxin XPU'

        _get_device_name._twinkle_xpu_stub = True
        xp.get_device_name = _get_device_name


def ensure_bkcl_nonuniform_env() -> None:
    """Enable BKCL's non-uniform-visible-devices mode for Kunlunxin XPU.

    BKCL keys ranks by local device index, so one-visible-card-per-worker layouts (every rank
    at local index 0) collide; ``BKCL_NONUNIFORM_VISIBLE_DEVICES`` maps ranks by PCI address
    instead. Set by default unless the user has explicitly set the variable.
    """
    os.environ.setdefault('BKCL_NONUNIFORM_VISIBLE_DEVICES', '1')


class XPU(GPU):

    ray_resource_name = 'GPU'

    @staticmethod
    def visible_device_env():
        # Kunlunxin XPU runtime takes over CUDA_VISIBLE_DEVICES semantics.
        return 'CUDA_VISIBLE_DEVICES'

    @classmethod
    def set_extra_envs(cls, env_vars: dict[str, str]) -> None:
        # A worker holding more than one card is a multi-card process: BKCL keys its ranks by
        # local index (NONUNIFORM=0), so the visible list must be the physical card order.
        # Single-card workers stay on NONUNIFORM=1 (set by ensure_bkcl_nonuniform_env), where
        # BKCL maps their colliding local index 0 by PCI address. The caller already wrote this
        # worker's cards into env_vars[visible_device_env()].
        own_cards = sorted(int(r) for r in env_vars[cls.visible_device_env()].split(','))
        if len(own_cards) > 1:
            env_vars[cls.visible_device_env()] = ','.join(map(str, own_cards))
            env_vars['BKCL_NONUNIFORM_VISIBLE_DEVICES'] = '0'

    @staticmethod
    def device_prefix():
        # torch_xmlir symbol-rewrites torch.cuda to XPU, so tensors live on
        # 'cuda:N' devices from PyTorch's point of view.
        return 'cuda'

    @staticmethod
    def get_local_device(idx, **kwargs) -> str:
        return f'cuda:{idx}'

    @staticmethod
    def device_backend(platform: str = None):
        # BKCL is mounted into torch as the 'nccl' backend (XCCL).
        return 'nccl'

    @staticmethod
    def supports_device_ipc() -> bool:
        # XPU copy_kernel rejects CUDA-IPC mappings rebuilt onto a different
        # local device (copy_kernel.cpp:475 INVALID PARAMETER). Fall back to
        # shared-memory buckets so each TP worker copies from host onto its
        # own card, matching v4's cross-device fallback.
        return False

    @staticmethod
    def get_vllm_device_uuid(device_id: int = 0) -> str:
        # torch_xmlir rewrites torch.cuda onto XPU and honors CUDA_VISIBLE_DEVICES,
        # so properties(device_id).uuid is the physical card behind the local index.
        # xpu-smi ignores CUDA_VISIBLE_DEVICES and numbers cards physically, so asking
        # it with a local index maps every single-card worker to physical card 0.
        try:
            import torch
            uuid = getattr(torch.cuda.get_device_properties(device_id), 'uuid', None)
            if uuid:
                return str(uuid).removeprefix('GPU-')
        except Exception:
            pass
        try:
            from vllm.platforms import current_platform
        except ImportError:
            # A SGLang-only deployment has no vllm; treat it like a vllm that does not
            # implement get_device_uuid so the xpu-smi fallback chain below still runs.
            current_platform = None
        try:
            if current_platform is None:
                raise NotImplementedError
            return current_platform.get_device_uuid(device_id)
        except NotImplementedError:
            bus_id = _get_xpu_bus_id_from_xpu_smi(device_id)
            if bus_id:
                return bus_id
            xpu_uuid = _get_xpu_uuid_from_xpu_smi(device_id)
            if xpu_uuid:
                return xpu_uuid
            # Deterministic fallback so both sides compute the same socket name.
            visible = os.environ.get(XPU.visible_device_env())
            raw = f'{socket.gethostname()}:{visible}:{device_id}'
            return hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]

    @staticmethod
    def bootstrap() -> None:
        ensure_xpu_compat()
        # Map single-card-per-worker ranks (all LOCAL_RANK=0) by physical PCI id instead of the
        # colliding local index.
        ensure_bkcl_nonuniform_env()

    @staticmethod
    def requires_unbound_default_pg() -> bool:
        # BKCL's ProcessGroupXCCL has no perform_nocolor_split; a leftover bound_device_id makes
        # Megatron's new_group take the comm-split path and crash.
        return True

    @staticmethod
    def binds_device_id_to_process_group() -> bool:
        # Same crash as requires_unbound_default_pg: never let the binding in.
        return False

    @staticmethod
    def requires_unbound_pg_for_subgroups() -> bool:
        # Megatron may run on a default PG twinkle did not initialize, so clear the binding again
        # immediately before initialize_model_parallel.
        return True

    @staticmethod
    def communicator_backend() -> str:
        # BKCL answers to 'nccl' in torch, but a directly built ProcessGroupNCCL deadlocks when
        # two ranks share a local device index; the xccl backend builds ProcessGroupXCCL instead.
        return 'xccl'

    @staticmethod
    def ray_resources():
        # No nvidia-smi on XPU, so Ray autodetects zero GPUs; register the count explicitly.
        # RayHelper routes the 'GPU' key through num_gpus (Ray rejects default names in resources=).
        try:
            import torch

            gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except (ImportError, AttributeError, RuntimeError):
            return {}
        return {'GPU': float(gpu_count)} if gpu_count > 0 else {}

    @staticmethod
    def checkpoint_engine():
        # Must override GPU's NCCL engine: directly constructing ProcessGroupNCCL hangs when two
        # ranks share a local device index.
        from twinkle.checkpoint_engine import XCCLCheckpointEngine
        return XCCLCheckpointEngine, {}
