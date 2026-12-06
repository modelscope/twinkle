# Copyright (c) ModelScope Contributors. All rights reserved.
"""twinkle_server.utils must re-export only the two dependency-light helpers, not the heavy machinery."""
import twinkle_server.utils as bucket

# The two genuinely dependency-free helpers the five call sites actually use.
_LIGHT_EXPORTS = ('get_template_for_model', 'wrap_builder_with_device_group_env')
# The heavy machinery that must no longer be re-exported through the bucket.
_HEAVY_EXPORTS = (
    'TaskQueueMixin',
    'TaskQueueConfig',
    'RateLimiter',
    'QueueState',
    'TaskStatus',
    'SessionResourceMixin',
    'AdapterManagerMixin',
    'ProcessorManagerMixin',
)


def test_bucket_exports_only_light_helpers():
    for name in _LIGHT_EXPORTS:
        assert hasattr(bucket, name), f'{name} should be re-exported by the utils bucket'
    leaked = [name for name in _HEAVY_EXPORTS if hasattr(bucket, name)]
    assert not leaked, f'utils bucket must not re-export heavy machinery: {leaked}'
