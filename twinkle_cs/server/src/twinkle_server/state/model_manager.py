# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
import functools
import time
from collections.abc import Iterable
from typing import Any

from twinkle_server.exceptions import ResourceQuotaExceededError
from .backend.base import StateBackend
from .base import BaseManager
from .models import ModelRecord
from .replica_registry import ReplicaRegistry

# Own keyspace so token counts are never picked up by ``model::*`` scans; maintained via
# update_atomic so two concurrent adds with the same token cannot both pass the limit check.
_TOKEN_COUNT_PREFIX = 'token_count::'


def _counter_delta_transform(existing: object, *, delta: int) -> int:
    """Atomic per-token counter transform (module-level for pickling).

    Missing/non-int values count as 0 and the stored count never goes negative; an int
    is always returned so ``update_atomic`` always writes the new value.
    """
    current = existing if isinstance(existing, int) else 0
    new = current + delta
    return new if new > 0 else 0


async def _remove_with_record(manager: ModelManager, model_id: str, record: ModelRecord) -> bool:
    """Remove a known record without exposing it in the public method signature."""
    removed = await BaseManager.remove(manager, model_id)
    if not removed:
        return False
    if record.token:
        await manager._backend.update_atomic(
            manager._token_count_key(record.token),
            functools.partial(_counter_delta_transform, delta=-1),
        )
    return True


def lora_usage(capacities: dict[str, int], records: Iterable[ModelRecord], tokens: list[str]) -> dict[str, Any]:
    """A LoRA is used when its record sits on a replica that has LoRA capacity."""
    replicas = {identity for identity, capacity in capacities.items() if capacity > 0}
    usage = dict.fromkeys(tokens, 0)
    used = 0
    for record in records:
        if record.replica_id not in replicas:
            continue
        used += 1
        if record.token in usage:
            usage[record.token] += 1
    total = sum(capacities[identity] for identity in replicas)
    return {'max_loras': total, 'used_loras': used, 'free_loras': max(0, total - used), 'usage': usage}


class ModelManager(BaseManager[ModelRecord]):
    """Manages registered models with backend-derived per-token / per-replica indexes.

    Expiry is based on ``created_at``. A model is also considered expired if
    its owning session has already been removed (cascade expiry).
    Enforces a per-token model limit across all model instances (server-global).
    """

    def __init__(self, backend: StateBackend, expiration_timeout: float, per_token_model_limit: int = 30) -> None:
        super().__init__(backend, 'model::', ModelRecord, expiration_timeout)
        self._per_token_model_limit = per_token_model_limit
        self._replicas = ReplicaRegistry(backend)

    # ----- Index Rebuild -------------------------------------------------- #

    def _token_count_key(self, token: str) -> str:
        return f'{_TOKEN_COUNT_PREFIX}{token}'

    async def rebuild_indexes(self) -> None:
        """Rebuild the per-token model counters from the persisted ``model::*`` records.

        The training controller rebuilds these derived counters after orphan recovery
        and before admitting work.
        """
        all_records = await self.get_all()
        counts: dict[str, int] = {}
        for record in all_records.values():
            if record.token:
                counts[record.token] = counts.get(record.token, 0) + 1

        # Reset any stale counters, then write the recomputed ones.
        stale_keys = await self._backend.keys(f'{_TOKEN_COUNT_PREFIX}*')
        for key in stale_keys:
            await self._backend.delete(key)
        for token, count in counts.items():
            await self._backend.set(self._token_count_key(token), count)

    # ----- Capacity ------------------------------------------------------- #

    async def get_capacity_info(self) -> dict[str, int]:
        """Return global LoRA capacity across all registered replicas."""
        usage = await self.get_lora_usage([])
        usage.pop('usage')
        return usage

    async def get_lora_usage(self, tokens: list[str]) -> dict[str, Any]:
        """Return global LoRA capacity plus the loaded-LoRA count of each given token."""
        return lora_usage(await self._replicas.get_all(), (await self.get_all()).values(), tokens)

    # ----- Replica Registration ------------------------------------------ #

    async def register_replica(self, replica_id: str, max_loras: int) -> None:
        """Register a replica and its LoRA capacity in the shared backend."""
        await self._replicas.register(replica_id, max_loras)

    async def unregister_replica(self, replica_id: str) -> None:
        """Remove a replica's capacity entry and any models it owns."""
        loaded = await self._models_for_replica(replica_id)
        for model_id in loaded:
            await self.remove(model_id)
        await self._replicas.unregister(replica_id)

    async def unregister_replica_capacity(self, replica_id: str) -> None:
        """Remove capacity and heartbeat only; model records are retired by the owning lifecycle controller."""
        await self._replicas.unregister(replica_id)

    async def save_record(self, model_id: str, record: ModelRecord) -> None:
        # Update without re-applying quota; cannot reuse add().
        await self._backend.set(self._make_key(model_id), record.model_dump())

    async def get_training_records(self, namespace: str | None = None, *, model_ids: list[str] | None = None):
        from .training_records import TrainingRecord
        keys = (await self._backend.keys('model::*') if model_ids is None
                else [self._make_key(model_id) for model_id in model_ids])
        return [
            TrainingRecord.model_validate(value) for value in await self._backend.mget(keys) if isinstance(value, dict)
            and value.get('controller_epoch') and (namespace is None or value.get('training_namespace') == namespace)
        ]

    async def touch_replica_last_seen(self, replica_id: str) -> None:
        """Refresh a replica's liveness timestamp."""
        await self._replicas.touch_last_seen(replica_id)

    async def get_alive_replica_ids(self, liveness_threshold: float) -> set[str]:
        """Return replicas considered alive.

        Alive when ``last_seen`` is within ``liveness_threshold``, or when a ``max_loras``
        entry exists without a ``last_seen`` yet (avoids orphaning in-flight tasks).
        """
        registered = await self._replicas.get_all()
        last_seen = await self._replicas.get_all_last_seen()
        now = time.time()
        alive: set[str] = set()
        for rid in set(registered) | set(last_seen):
            ls = last_seen.get(rid)
            if (ls is None and rid in registered) or (ls is not None and (now - ls) <= liveness_threshold):
                alive.add(rid)
        return alive

    # ----- CRUD ----------------------------------------------------------- #

    async def add(self, model_id: str, record: ModelRecord) -> None:
        """Store a record, enforcing the per-token model limit atomically.

        The counter is incremented via ``update_atomic`` before the record write; on
        quota overflow or a failed write the increment is rolled back so the counter
        never drifts above the real model count.

        Raises ResourceQuotaExceededError when the per-token quota would be exceeded.
        """
        token = record.token
        if not token:
            # No token → no per-token limit to enforce.
            await super().add(model_id, record)
            return

        key = self._token_count_key(token)
        # The transform always returns an int, so update_atomic always writes
        # and returns the new count (it never no-ops here).
        new_count = await self._backend.update_atomic(
            key,
            functools.partial(_counter_delta_transform, delta=1),
        )
        if new_count > self._per_token_model_limit:
            # Roll the speculative increment back and reject. ``new_count - 1``
            # is the count that was already present before this add.
            await self._backend.update_atomic(key, functools.partial(_counter_delta_transform, delta=-1))
            raise ResourceQuotaExceededError(
                f'Model quota exceeded for this token: {new_count - 1}/{self._per_token_model_limit} models')

        try:
            await super().add(model_id, record)
        except Exception:
            # Keep the counter consistent with the persisted records.
            await self._backend.update_atomic(key, functools.partial(_counter_delta_transform, delta=-1))
            raise

    async def remove(self, model_id: str) -> bool:
        """Remove a record by ID and decrement its token quota counter."""
        record = await self.get(model_id)
        if record is None:
            return False
        return await _remove_with_record(self, model_id, record)

    # ----- Cleanup -------------------------------------------------------- #

    async def cleanup_expired(self, cutoff_time: float, expired_session_ids: list[str]) -> int:
        """Remove models older than ``cutoff_time`` or whose owning session expired."""
        session_set = set(expired_session_ids)
        all_records = await self.get_all()
        expired_ids: list[str] = []
        for model_id, record in all_records.items():
            if record.controller_epoch is not None:
                # Managed training has one lifecycle writer: TrainingController.
                continue
            if record.session_id and record.session_id in session_set:
                expired_ids.append(model_id)
                continue
            created_at = self._parse_timestamp(record.created_at)
            if created_at < cutoff_time:
                expired_ids.append(model_id)
        for model_id in expired_ids:
            await _remove_with_record(self, model_id, all_records[model_id])
        return len(expired_ids)

    # ----- Backend-derived helpers --------------------------------------- #

    async def _models_for_replica(self, replica_id: str) -> list[str]:
        all_records = await self.get_all()
        return [mid for mid, r in all_records.items() if r.replica_id == replica_id]
