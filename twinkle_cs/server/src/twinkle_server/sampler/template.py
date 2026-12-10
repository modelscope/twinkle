# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle_server.utils import get_template_for_model
from typing import Any


def sampler_template_config(
    model_id: str,
    sampler_type: str,
    template: dict[str, Any] | None,
    engine_args: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return the configured template or the startup defaults for this sampler."""
    if template:
        return dict(template)

    config: dict[str, Any] = {'template_cls': get_template_for_model(model_id), 'model_id': model_id}
    if sampler_type in ('vllm', 'vllm_async'):
        trust = (engine_args or {}).get('trust_remote_code')
        if trust is not None:
            config['trust_remote_code'] = trust
    return config
