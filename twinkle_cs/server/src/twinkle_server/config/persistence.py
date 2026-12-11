# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
from pydantic import BaseModel, ConfigDict
from typing import Literal


class PersistenceConfig(BaseModel):
    """Configuration for state persistence backend."""

    model_config = ConfigDict(extra='forbid')

    mode: Literal['memory', 'redis'] = 'memory'
    redis_url: str | None = None  # required for redis mode
    key_prefix: str = ''  # optional global key prefix

    def to_env_vars(self) -> dict[str, str]:
        """Serialize this config to env var key/value pairs for worker propagation."""
        env: dict[str, str] = {'TWINKLE_PERSISTENCE_MODE': self.mode}
        if self.redis_url:
            env['TWINKLE_PERSISTENCE_REDIS_URL'] = self.redis_url
        if self.key_prefix:
            env['TWINKLE_PERSISTENCE_KEY_PREFIX'] = self.key_prefix
        return env

    @classmethod
    def from_env(cls) -> PersistenceConfig | None:
        """Reconstruct from launcher env vars; ``None`` when
        ``TWINKLE_PERSISTENCE_MODE`` is unset (distinct from memory mode)."""
        mode = os.environ.get('TWINKLE_PERSISTENCE_MODE')
        if not mode:
            return None
        return cls(
            mode=mode,
            redis_url=os.environ.get('TWINKLE_PERSISTENCE_REDIS_URL'),
            key_prefix=os.environ.get('TWINKLE_PERSISTENCE_KEY_PREFIX', ''),
        )
