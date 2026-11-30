# Copyright (c) ModelScope Contributors. All rights reserved.
import os

from .base import Platform


class GPU(Platform):

    @staticmethod
    def visible_device_env():
        return 'CUDA_VISIBLE_DEVICES'

    @staticmethod
    def device_prefix():
        return 'cuda'

    @staticmethod
    def get_local_device(idx, **kwargs) -> str:
        return f'cuda:{idx}'

    @staticmethod
    def device_backend(platform: str = None):
        return 'nccl'

    @staticmethod
    def communicator_backend() -> str:
        return 'nccl'

    @staticmethod
    def get_vllm_device_uuid(device_id: int = 0) -> str:
        try:
            from vllm.platforms import current_platform
        except ImportError:
            # A SGLang-only deployment has no vllm, but the colocate IPC rendezvous still needs a
            # device id both peers derive identically. torch reports the same CUDA UUID vllm does,
            # minus vllm's 'GPU-' prefix, so the endpoint agrees whichever side has vllm.
            import torch
            return f'GPU-{torch.cuda.get_device_properties(device_id).uuid}'
        return current_platform.get_device_uuid(device_id)

    @staticmethod
    def get_device_rng_state():
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_rng_state()
        return None

    @staticmethod
    def set_device_rng_state(state) -> None:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(state)

    @staticmethod
    def get_device_rng_state_all():
        # All visible devices: torch.manual_seed reseeds every one of them, so a temporary
        # reseed must be undone everywhere. XPU (torch_xmlir) and Metax (MACA) inherit this
        # through their CUDA-compat torch.cuda namespace.
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_rng_state_all()
        return None

    @staticmethod
    def set_device_rng_state_all(states) -> None:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states)

    @staticmethod
    def checkpoint_engine():
        from twinkle.checkpoint_engine import NCCLCheckpointEngine
        return NCCLCheckpointEngine, {}

    @staticmethod
    def device_module():
        import torch
        return torch.cuda if torch.cuda.is_available() else None

    @staticmethod
    def apply_determinism() -> None:
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
        os.environ['FLASH_ATTENTION_DETERMINISTIC'] = '1'
        import torch
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
