# Copyright (c) ModelScope Contributors. All rights reserved.
"""Direct object-store I/O for Megatron dist checkpoints through NVIDIA Multi-Storage Client (MSC).

Megatron-Core routes ``dist_checkpointing.save`` / ``load`` through MSC once its
``MultiStorageClientFeature`` is enabled: every rank then writes its shards straight to ``s3://`` and
reads back only the byte ranges it needs, with no local copy of the checkpoint. This module enables the
feature for an ``s3://`` URL and points MSC at the bucket with the same region / endpoint twinkle's own
fsspec filesystems use (``--storage_region`` / ``--storage_options`` / ``FSSPEC_S3``).

Needs ``pip install "multi-storage-client[boto3]"``. Credentials come from boto3's default chain. A user
``MSC_CONFIG`` is left untouched (its profiles / path mappings then decide where each URL goes).
"""
import os
import tempfile
from urllib.parse import urlparse

import json

from .storage import storage_options

_buckets: dict = {}
_owned_config = None


def _profile(bucket: str) -> str:
    return f'twinkle-s3-{bucket}'


def _write_config() -> None:
    global _owned_config
    config = {'profiles': {}, 'path_mapping': {}}
    for bucket, options in _buckets.items():
        config['profiles'][_profile(bucket)] = {
            'storage_provider': {'type': 's3', 'options': {'base_path': bucket, **options}}}
        config['path_mapping'][f's3://{bucket}/'] = f'msc://{_profile(bucket)}/'
    if _owned_config is None:
        fd, _owned_config = tempfile.mkstemp(prefix='twinkle-msc-', suffix='.json')
        os.close(fd)
    with open(_owned_config, 'w') as f:
        json.dump(config, f)
    os.environ['MSC_CONFIG'] = _owned_config  # inherited by mcore's async writer processes


def enable_for(url: str) -> None:
    """Route Megatron-Core's dist-checkpoint I/O through MSC, so ``url`` (``s3://bucket/...``) is used in place.

    Idempotent. The feature stays on for the rest of the process: an async save finalizes later, on
    another thread, and must still see it. Local paths keep working through MSC's POSIX profile.
    """
    parsed = urlparse(url)
    if parsed.scheme != 's3':
        raise ValueError(f'{url}: direct dist-checkpoint I/O supports s3:// only.')
    try:
        import multistorageclient  # noqa: F401
        from megatron.core.msc_utils import MultiStorageClientFeature
    except ImportError as e:
        raise ImportError('Direct dist-checkpoint I/O needs the Multi-Storage Client: '
                          '`pip install "multi-storage-client[boto3]"`.') from e
    bucket = parsed.netloc
    user_config = os.environ.get('MSC_CONFIG') and os.environ.get('MSC_CONFIG') != _owned_config
    if bucket not in _buckets and not user_config:
        client_kwargs = storage_options('s3://').get('client_kwargs') or {}
        options = {}
        endpoint = client_kwargs.get('endpoint_url') or os.environ.get('AWS_ENDPOINT_URL_S3') \
            or os.environ.get('AWS_ENDPOINT_URL')
        if endpoint:
            options['endpoint_url'] = endpoint
        if client_kwargs.get('region_name'):
            options['region_name'] = client_kwargs['region_name']
        _buckets[bucket] = options
        _write_config()
        _reset_msc_cache()
    MultiStorageClientFeature.enable()
    _use_range_reads()


def _use_range_reads() -> None:
    """Make mcore's dist-ckpt reader fetch exactly the byte ranges a rank loads.

    MSC's stock ``MultiStorageFileSystemReader`` opens every needed shard file with ``prefetch_file=True``
    (a whole-file download, repeated when ``thread_count > 1`` and no MSC cache is configured), and MSC's
    ranged stream buffers 32 MiB chunks that a seek discards. DCP's own ``FsspecReader`` seeks to each
    item's offset and reads its length; over s3fs with ``cache_type='none'`` that is one ranged GET per
    item, with the same region / endpoint / credentials as every other twinkle S3 access.
    """
    from megatron.core.dist_checkpointing.strategies import torch as mcore_torch
    if getattr(mcore_torch._get_filesystem_reader, '_twinkle_ranged', False):
        return
    try:
        from torch.distributed.checkpoint.fsspec_filesystem import FsspecReader
    except ImportError:  # torch < 2.10 (and builds that only ship the private module)
        from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader

    original = mcore_torch._get_filesystem_reader

    def _get_filesystem_reader(checkpoint_dir, cache_metadata=False):
        if not str(checkpoint_dir).startswith('s3://'):
            return original(checkpoint_dir, cache_metadata=cache_metadata)
        return FsspecReader(str(checkpoint_dir), **storage_options('s3://'), default_cache_type='none')

    _get_filesystem_reader._twinkle_ranged = True
    mcore_torch._get_filesystem_reader = _get_filesystem_reader
    # serialization imported the function by name (load_common_state_dict reads the non-tensor items
    # through it); left alone, that path downloads every shard file whole on every rank.
    from megatron.core.dist_checkpointing import serialization
    if getattr(serialization, '_get_filesystem_reader', None) is original:
        serialization._get_filesystem_reader = _get_filesystem_reader


def _reset_msc_cache() -> None:
    """Drop MSC's cached clients and routes (keyed by the MSC_CONFIG path we just rewrote)."""
    try:
        from multistorageclient import shortcuts
    except ImportError:
        return
    for name in ('_STORAGE_CLIENT_CACHE', '_PATH_MAPPING_CACHE'):
        cache = getattr(shortcuts, name, None)
        if isinstance(cache, dict):
            cache.clear()
