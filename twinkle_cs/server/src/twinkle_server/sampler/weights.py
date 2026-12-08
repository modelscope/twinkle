# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import glob
import os
from contextlib import asynccontextmanager
from safetensors import SafetensorError

from twinkle.hub import HubOperation
from twinkle.utils import FullWeightLoadError
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.checkpoint.checkpoint_manager import await_checkpoint_io
from twinkle_server.exceptions import RequestRejectedError
from twinkle_server.task_queue.backend_gate import BACKEND_TIMEOUT_EXCEPTIONS


def is_full_checkpoint(resolved_uri: str | None) -> bool:
    if not resolved_uri:
        return False
    if os.path.isfile(os.path.join(resolved_uri, 'adapter_config.json')):
        return False
    if os.path.isabs(resolved_uri) and not os.path.isdir(resolved_uri):
        raise RequestRejectedError(f'Checkpoint directory does not exist: {resolved_uri}')
    if os.path.isdir(resolved_uri) and not (os.path.isfile(os.path.join(resolved_uri, 'model.safetensors.index.json'))
                                            or glob.glob(os.path.join(resolved_uri, '*.safetensors'))):
        raise RequestRejectedError(f'No .safetensors weights found under {resolved_uri}')
    return True


async def resolve_sampler_weights(
    service, resolved_uri: str | None, *, full_checkpoint=None, allow_full_checkpoint: bool = False
) -> str | None:
    """Load base weights or return the adapter path."""
    if full_checkpoint is None:
        full_checkpoint = is_full_checkpoint(resolved_uri)
        if full_checkpoint:
            if not allow_full_checkpoint:
                raise RequestRejectedError('Full checkpoint loading is only available through sampler management.')
            return await service.sampling_guard.run(
                lambda: resolve_sampler_weights(
                    service, resolved_uri, full_checkpoint=True, allow_full_checkpoint=allow_full_checkpoint),
                exclusive=True)
    if not full_checkpoint:
        return resolved_uri or None
    if not allow_full_checkpoint:
        raise RequestRejectedError('Full checkpoint loading is only available through sampler management.')
    try:
        await service.call_backend(service.sampler.load_full_weights_from_path, resolved_uri)
    except (FullWeightLoadError, *BACKEND_TIMEOUT_EXCEPTIONS) as error:
        service.sampling_guard.invalidate_weights(error)
        raise
    except (ValueError, OSError, KeyError, SafetensorError) as error:
        raise RequestRejectedError(str(error)) from error
    return None


async def sample_with_weights(service, resolved_uri: str | None, generate, *, full_checkpoint: bool | None = None):
    """Keep a full checkpoint's load and generation in the same exclusive job."""
    if full_checkpoint is None:
        full_checkpoint = is_full_checkpoint(resolved_uri)
    if full_checkpoint:
        raise RequestRejectedError('Full checkpoint loading is only available through sampler management.')

    async def job():
        adapter_path = await resolve_sampler_weights(service, resolved_uri, full_checkpoint=full_checkpoint)
        return await generate(adapter_path)

    return await service.sampling_guard.run(job, exclusive=full_checkpoint)


@asynccontextmanager
async def hold_sampling_checkpoint(token, uri, *, physical_path=None):
    manager = create_checkpoint_manager(token)
    async with manager.hold_adapter_uri(uri, physical_path=physical_path) as (path, managed):
        if not managed and path and not os.path.isabs(path) and not os.path.exists(path):
            # Unresolved hub repo ids must be downloaded server-side: is_full_checkpoint only
            # inspects the local filesystem and would misroute hub adapters as full checkpoints.
            path = await asyncio.to_thread(HubOperation.download_model, path, token=token)
        yield path, managed


async def sample_with_checkpoint(service, request, token, uri, generate, *, client_type='twinkle'):
    if not uri:
        return await sample_with_weights(service, None, generate)
    async with hold_sampling_checkpoint(
        token, uri, physical_path=request.scope.get('state', {}).get('checkpoint_path'),
    ) as (path, _):
        if client_type == 'tinker' and path and not await asyncio.to_thread(os.path.exists, path):
            raise RequestRejectedError(f'Adapter URI {uri} does not exist. Please check the model path.')
        sampling = sample_with_weights(service, path, generate)
        if uri.startswith('twinkle://'):
            return await await_checkpoint_io(asyncio.create_task(sampling))
        return await sampling
