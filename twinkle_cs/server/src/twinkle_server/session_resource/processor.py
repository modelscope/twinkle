# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from abc import abstractmethod

from twinkle.utils.logger import get_logger
from .base import SessionResourceMixin

logger = get_logger()


class ProcessorManagerMixin(SessionResourceMixin):
    """Processor lifecycle mixin with session-based expiration and a per-token limit.

    Subclasses call _init_processor_manager() in __init__ and override
    _on_processor_expired() to handle cleanup.
    """

    # Set resource type for logging
    _resource_type = 'Processor'

    def _init_processor_manager(
        self,
        processor_timeout: float = 1800.0,
        per_token_processor_limit: int = 20,
    ) -> None:
        """Initialize the processor manager.

        Args:
            processor_timeout: Session inactivity timeout in seconds.
            per_token_processor_limit: Maximum active processors per user token.
        """
        self._init_resource_manager(
            resource_timeout=processor_timeout,
            resource_max_lifetime=None,  # No max lifetime for processors
        )
        self._per_token_processor_limit = per_token_processor_limit
        # The countdown runs every 10 seconds. A 30-second lease tolerates two
        # missed renewals while still bounding stale reservations after a crash.
        self._processor_quota_lease_seconds = 30.0

    async def _on_resource_liveness_confirmed(self, resource_id: str) -> bool:
        """Renew this processor's shared quota lease after a healthy probe."""
        info = self._resource_records.get(resource_id)
        if info is None:
            return False
        try:
            renewed = await self.state.renew_processor_quota(
                info['token'],
                resource_id,
                lease_seconds=self._processor_quota_lease_seconds,
            )
        except Exception as exc:
            # Keep the local processor during a transient backend outage; once recovered, a
            # lost/expired reservation returns False and the countdown loop removes it.
            logger.warning('[ProcessorManager] Failed to renew quota lease for %s: %r', resource_id, exc)
            return True
        if not renewed:
            logger.warning('[ProcessorManager] Quota lease for %s was lost; expiring local processor', resource_id)
        return renewed

    async def _on_resource_expired(self, resource_id: str) -> None:
        """Base-class expiry hook; forwards to the supported extension point
        ``_on_processor_expired``."""
        await self._on_processor_expired(resource_id)

    @abstractmethod
    async def _on_processor_expired(self, processor_id: str) -> None:
        """Hook called when a processor's session expires."""
        ...
