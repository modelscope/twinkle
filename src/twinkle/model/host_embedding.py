# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import shutil
import tempfile
import torch
import torch.distributed as dist
from collections.abc import Mapping, Sequence
from torch import nn

from twinkle import get_logger

logger = get_logger()

_FALSEY_ENV = frozenset({'', '0', 'false', 'no', 'off'})
_SHM_DIR = '/dev/shm'
_SHM_MIN_HEADROOM_BYTES = 64 * 1024 * 1024
# Keep each Gloo broadcast chunk well below 2 GiB (INT32 collective limits).
_GLOO_BROADCAST_CHUNK_ELEMS = 64 * 1024 * 1024


def _parse_offload_override() -> bool | None:
    """Resolve optional ``NGRAM_EMBEDDING_CPU_OFFLOAD`` / ``PLE_CPU_OFFLOAD`` override."""
    raw = os.environ.get('NGRAM_EMBEDDING_CPU_OFFLOAD')
    if raw is None:
        raw = os.environ.get('PLE_CPU_OFFLOAD')
    if raw is None:
        return None
    return raw.strip().lower() not in _FALSEY_ENV


def _shm_enabled() -> bool:
    raw = os.environ.get('TWINKLE_PLE_SHM')
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSEY_ENV


def _dtype_from_name(name: str) -> torch.dtype:
    dtype = getattr(torch, name.split('.')[-1], None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f'Unsupported torch dtype name {name!r}.')
    return dtype


def _iter_ple_ngram_slots(model: nn.Module, *, include_pinned: bool = False):
    """Yield ``(ngram_fqn, ple_embedding_container, ngram_embedding)`` for Qwen4 PLE layers."""
    seen: set[int] = set()
    for mod_name, module in model.named_modules():
        ple_embedding = module._modules.get('ple_embedding')
        if not isinstance(ple_embedding, nn.Module):
            continue
        ngram_mod = ple_embedding._modules.get('ngram_embedding')
        if isinstance(ngram_mod, HostEmbedding):
            if not include_pinned:
                continue
        elif not isinstance(ngram_mod, nn.Embedding):
            continue
        mod_id = id(ple_embedding)
        if mod_id in seen:
            continue
        seen.add(mod_id)
        ple_fqn = f'{mod_name}.ple_embedding' if mod_name else 'ple_embedding'
        yield f'{ple_fqn}.ngram_embedding', ple_embedding, ngram_mod


def _should_offload_ple_embedding(ngram_mod: nn.Module, forced: bool | None) -> bool:
    if forced is False:
        return False
    if isinstance(ngram_mod, HostEmbedding):
        return True
    weight = getattr(ngram_mod, 'weight', None)
    if weight is None:
        return False
    return forced if forced is not None else not weight.requires_grad


def _lookup_source_weight(param_name: str, source_state: Mapping[str, torch.Tensor] | None) -> torch.Tensor | None:
    if not source_state:
        return None
    candidates = [param_name]
    stripped = param_name
    while stripped.startswith('base_model.model.'):
        stripped = stripped[len('base_model.model.'):]
        candidates.append(stripped)
    for key in list(candidates):
        if '.base_layer.' in key or key.endswith('.base_layer'):
            no_base = '.'.join(seg for seg in key.split('.') if seg != 'base_layer')
            if no_base not in candidates:
                candidates.append(no_base)
    for key in candidates:
        tensor = source_state.get(key)
        if torch.is_tensor(tensor) and not tensor.is_meta:
            return tensor
    return None


def _unlink_quietly(paths: Sequence[str]) -> None:
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning('Failed to unlink temporary PLE shm file %s: %s', path, exc)


def _iter_ple_ngram_embeddings(model: nn.Module):
    """Yield ``(ple_embedding_container, ngram_embedding)`` pairs for Qwen4 PLE layers."""
    for _, ple_embedding, ngram_mod in _iter_ple_ngram_slots(model, include_pinned=False):
        yield ple_embedding, ngram_mod


class HostEmbedding(nn.Module):
    """Keep a frozen table on CPU while returning lookups to the input device.

    The table is deliberately not a child parameter or buffer: FSDP must not
    broadcast or all-gather it onto the accelerator. Full checkpoint collection
    includes it explicitly; adapter checkpoints retain the base checkpoint reference.
    Gathering into a pinned staging buffer lets the device copy run asynchronously.
    """

    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        if embedding.weight.requires_grad or embedding.weight.is_meta:
            raise ValueError('HostEmbedding requires a materialized, frozen embedding table.')
        embedding.to(device='cpu')
        object.__setattr__(self, '_embedding', embedding)
        object.__setattr__(self, '_staging', None)

    @property
    def weight(self):
        return self._embedding.weight

    def _staging_buffer(self, n: int, use_event: bool):
        table = self._embedding.weight
        buffer, event = self._staging or (None, None)
        if buffer is None or buffer.shape[0] < n:
            if event is not None:
                event.synchronize()  # an in-flight copy may still be reading the old buffer
            # Later training steps also write into buffers allocated during inference.
            with torch.inference_mode(False):
                buffer = torch.empty(n, table.shape[-1], dtype=table.dtype, pin_memory=torch.cuda.is_available())
            event = torch.cuda.Event() if use_event and buffer.is_pinned() else None
            object.__setattr__(self, '_staging', (buffer, event))
        return buffer[:n], event

    def forward(self, input_ids):
        if input_ids.device.type == 'cpu':
            return self._embedding(input_ids)
        table = self._embedding.weight
        ids = input_ids.detach().to('cpu', copy=False)
        # `torch.cuda.Event` only orders streams on CUDA devices.
        buffer, event = self._staging_buffer(ids.numel(), use_event=input_ids.device.type == 'cuda')
        if event is not None:
            event.synchronize()  # the previous asynchronous copy must land before refilling
        torch.index_select(table, 0, ids.reshape(-1).long(), out=buffer)
        rows = buffer.to(input_ids.device, non_blocking=event is not None)
        if event is not None:
            event.record()
        return rows.view(*input_ids.shape, table.shape[-1])

    @classmethod
    def _from_weight(cls, weight: torch.Tensor, *, padding_idx: int | None = None) -> 'HostEmbedding':
        emb = nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=padding_idx)
        return cls(emb)

    @classmethod
    def host_parameter_names(cls, model: nn.Module) -> set[str]:
        """Return qualified ``*.weight`` names of all host-pinned embeddings on ``model``."""
        return {
            f'{name}.weight' if name else 'weight'
            for name, module in model.named_modules() if isinstance(module, cls)
        }

    @classmethod
    def ple_parameter_names(cls, model: nn.Module) -> set[str]:
        """Return qualified ``*.weight`` names of all PLE n-gram embeddings on ``model``."""
        return {f'{fqn}.weight' for fqn, _, _ in _iter_ple_ngram_slots(model, include_pinned=True)}

    @classmethod
    def has_ple_embeddings_to_pin(cls, model: nn.Module) -> bool:
        """Return whether ``model`` has any PLE n-gram embedding eligible for host pinning."""
        forced = _parse_offload_override()
        if forced is False:
            return False
        return any(
            _should_offload_ple_embedding(ngram_mod, forced)
            for _, _, ngram_mod in _iter_ple_ngram_slots(model, include_pinned=True))

    @classmethod
    def freeze_offloaded_ple_embeddings(cls, model: nn.Module) -> int:
        """Freeze PLE n-gram tables when offload is forced, before optimizer creation.

        Runs identically on materialized and meta tensors so all ranks build matching
        optimizer parameter groups without including offloaded PLE tables.
        """
        if _parse_offload_override() is not True:
            return 0
        frozen = 0
        for _, _, ngram_mod in _iter_ple_ngram_slots(model, include_pinned=False):
            weight = getattr(ngram_mod, 'weight', None)
            if weight is None or not weight.requires_grad:
                continue
            weight.requires_grad_(False)
            frozen += 1
        if frozen:
            logger.warning(
                'NGRAM_EMBEDDING_CPU_OFFLOAD: freezing %d PLE n-gram table(s) prior to optimizer setup.',
                frozen,
            )
        return frozen

    @classmethod
    def pin_frozen_ple_embeddings(cls, model: nn.Module) -> int:
        """Pin Qwen4 PLE n-gram tables on CPU so FSDP2/device placement never moves them.

        Default (env unset): offloads only materialized frozen tables (e.g. LoRA), keeping
        trainable tables on the accelerator under full fine-tuning.
        ``NGRAM_EMBEDDING_CPU_OFFLOAD=1`` (or legacy ``PLE_CPU_OFFLOAD=1``) forces offload
        and freezes trainable tables; ``=0`` disables host pinning completely.
        """
        forced = _parse_offload_override()
        if forced is False:
            return 0
        pinned = 0
        pinned_by_emb_id: dict[int, HostEmbedding] = {}
        for ple_embedding, ngram_mod in _iter_ple_ngram_embeddings(model):
            weight = getattr(ngram_mod, 'weight', None)
            if weight is None or weight.is_meta:
                continue
            if not _should_offload_ple_embedding(ngram_mod, forced):
                continue
            emb_id = id(ngram_mod)
            host_emb = pinned_by_emb_id.get(emb_id)
            if host_emb is None:
                if weight.requires_grad:
                    weight.requires_grad_(False)
                    logger.warning(
                        'NGRAM_EMBEDDING_CPU_OFFLOAD: freezing and pinning PLE n-gram table on CPU host memory.')
                host_emb = cls(ngram_mod)
                pinned_by_emb_id[emb_id] = host_emb
            ple_embedding.ngram_embedding = host_emb
            pinned += 1
        return pinned

    @classmethod
    def pin_frozen_ple_embeddings_distributed(
        cls,
        model: nn.Module,
        *,
        local_source_rank: int,
        local_ranks: Sequence[int],
        source_state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> int:
        """Pin and distribute PLE n-gram tables to CPU ``HostEmbedding`` across node-local ranks.

        Used under ``memory_efficient_init=True`` (``use_meta=True``) before ``fully_shard`` and
        accelerator state-dict broadcasts so non-source meta ranks receive materialized host CPU
        tables with zero accelerator HBM allocation. Prefers unlinked ``/dev/shm`` shared memory
        to avoid N-way CPU RAM duplication across intra-node ranks, falling back cleanly to
        chunked CPU Gloo broadcast when ``/dev/shm`` is unavailable or constrained.
        """
        forced = _parse_offload_override()
        if forced is False:
            return 0

        targets = [(fqn, ple_emb, ngram_mod)
                   for fqn, ple_emb, ngram_mod in _iter_ple_ngram_slots(model, include_pinned=True)
                   if _should_offload_ple_embedding(ngram_mod, forced)]
        if not targets:
            return 0

        if not dist.is_initialized() or len(local_ranks) <= 1:
            return cls.pin_frozen_ple_embeddings(model)

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        is_source_rank = rank == local_source_rank

        # Keep requires_grad consistent on all ranks before distributing.
        for _, _, ngram_mod in targets:
            if not isinstance(ngram_mod, cls):
                weight = getattr(ngram_mod, 'weight', None)
                if weight is not None and weight.requires_grad:
                    weight.requires_grad_(False)

        mode = 'gloo'
        local_entries: list[dict[str, object]] = []
        shm_paths_to_unlink: list[str] = []

        if is_source_rank:
            # Resolve materialized CPU weights per unique embedding table.
            unique_tables: list[tuple[torch.Tensor, int | None]] = []
            emb_id_to_table_idx: dict[int, int] = {}
            resolved_slots: list[tuple[str, nn.Module, int, int | None]] = []
            for fqn, ple_emb, ngram_mod in targets:
                emb_id = id(ngram_mod)
                padding_idx = getattr(ngram_mod, 'padding_idx', None)
                if isinstance(ngram_mod, cls):
                    padding_idx = getattr(ngram_mod._embedding, 'padding_idx', None)
                if emb_id in emb_id_to_table_idx:
                    resolved_slots.append((fqn, ple_emb, emb_id_to_table_idx[emb_id], padding_idx))
                    continue

                weight = ngram_mod.weight
                if weight.is_meta:
                    src = _lookup_source_weight(f'{fqn}.weight', source_state_dict)
                else:
                    src = weight
                if src is None or src.is_meta:
                    continue
                cpu_src = src.detach().to('cpu').contiguous()
                table_idx = len(unique_tables)
                emb_id_to_table_idx[emb_id] = table_idx
                unique_tables.append((cpu_src, padding_idx))
                resolved_slots.append((fqn, ple_emb, table_idx, padding_idx))

            total_nbytes = sum(t.numel() * t.element_size() for t, _ in unique_tables)
            can_try_shm = (
                bool(unique_tables) and total_nbytes > 0 and _shm_enabled() and os.path.isdir(_SHM_DIR)
                and os.access(_SHM_DIR, os.W_OK | os.R_OK))
            if can_try_shm:
                try:
                    free_bytes = shutil.disk_usage(_SHM_DIR).free
                    headroom = max(_SHM_MIN_HEADROOM_BYTES, total_nbytes // 10)
                    can_try_shm = free_bytes >= total_nbytes + headroom
                except OSError:
                    can_try_shm = False

            table_hosts: list[HostEmbedding] = []
            table_paths: list[str | None] = []
            if can_try_shm:
                try:
                    for cpu_src, padding_idx in unique_tables:
                        nbytes = cpu_src.numel() * cpu_src.element_size()
                        fd, path = tempfile.mkstemp(prefix='twinkle_ple_', dir=_SHM_DIR)
                        os.chmod(path, 0o600)
                        os.close(fd)
                        shm_paths_to_unlink.append(path)
                        storage = torch.UntypedStorage.from_file(path, shared=True, nbytes=nbytes)
                        shared_tensor = torch.empty(0, dtype=cpu_src.dtype).set_(storage, 0, cpu_src.shape)
                        shared_tensor.copy_(cpu_src)
                        table_hosts.append(cls._from_weight(shared_tensor, padding_idx=padding_idx))
                        table_paths.append(path)
                    mode = 'shm'
                except (OSError, RuntimeError) as exc:
                    logger.warning(
                        'PLE /dev/shm sharing unavailable (%s); falling back to chunked CPU Gloo broadcast.',
                        exc,
                    )
                    _unlink_quietly(shm_paths_to_unlink)
                    shm_paths_to_unlink.clear()
                    table_hosts.clear()
                    table_paths.clear()
                    mode = 'gloo'

            if not table_hosts:
                for cpu_src, padding_idx in unique_tables:
                    table_hosts.append(cls._from_weight(cpu_src, padding_idx=padding_idx))
                    table_paths.append(None)

            # Bind source rank's HostEmbedding instances immediately and drop private references.
            for fqn, ple_emb, table_idx, _ in resolved_slots:
                host_emb = table_hosts[table_idx]
                ple_emb.ngram_embedding = host_emb
                w = host_emb.weight
                local_entries.append({
                    'fqn': fqn,
                    'table_idx': table_idx,
                    'shape': list(w.shape),
                    'dtype': str(w.dtype),
                    'nbytes': w.numel() * w.element_size(),
                    'path': table_paths[table_idx],
                })
            unique_tables.clear()

        try:
            rank_payload = ({
                'source_rank': rank,
                'local_ranks': list(local_ranks),
                'mode': mode,
                'entries': local_entries,
            } if is_source_rank else None)
            all_payloads: list[dict[str, object] | None] = [None] * world_size
            dist.all_gather_object(all_payloads, rank_payload)

            node_info = all_payloads[local_source_rank]
            entries = list(node_info['entries']) if node_info else []
            any_node_has_entries = any(bool(p and p['entries']) for p in all_payloads)
            if not any_node_has_entries:
                return 0

            target_by_fqn = {fqn: (ple_emb, ngram_mod) for fqn, ple_emb, ngram_mod in targets}

            open_ok = True
            if not is_source_rank and node_info and node_info['mode'] == 'shm' and entries:
                mapped_hosts: dict[int, HostEmbedding] = {}
                try:
                    for entry in entries:
                        table_idx = int(entry['table_idx'])
                        fqn = str(entry['fqn'])
                        ple_emb, ngram_mod = target_by_fqn[fqn]
                        host_emb = mapped_hosts.get(table_idx)
                        if host_emb is None:
                            shape = tuple(entry['shape'])
                            dtype = _dtype_from_name(str(entry['dtype']))
                            nbytes = int(entry['nbytes'])
                            path = str(entry['path'])
                            storage = torch.UntypedStorage.from_file(path, shared=True, nbytes=nbytes)
                            shared_tensor = torch.empty(0, dtype=dtype).set_(storage, 0, shape)
                            padding_idx = getattr(ngram_mod, 'padding_idx', None)
                            host_emb = cls._from_weight(shared_tensor, padding_idx=padding_idx)
                            mapped_hosts[table_idx] = host_emb
                        ple_emb.ngram_embedding = host_emb
                except (OSError, RuntimeError) as exc:
                    logger.warning(
                        'Rank %d failed to open shared PLE table (%s); requesting CPU Gloo broadcast fallback.',
                        rank,
                        exc,
                    )
                    open_ok = False

            all_status: list[bool | None] = [None] * world_size
            dist.all_gather_object(all_status, open_ok)
        finally:
            if shm_paths_to_unlink:
                _unlink_quietly(shm_paths_to_unlink)
                shm_paths_to_unlink.clear()

        # Identify every node requiring chunked CPU Gloo broadcast (either shm unavailable or open failed).
        gloo_node_groups: list[tuple[int, tuple[int, ...]]] = []
        for payload in all_payloads:
            if not payload or not payload['entries']:
                continue
            ranks_tuple = tuple(int(r) for r in payload['local_ranks'])
            if len(ranks_tuple) <= 1:
                continue
            node_open_ok = all(bool(all_status[r]) for r in ranks_tuple)
            if payload['mode'] != 'shm' or not node_open_ok:
                gloo_node_groups.append((int(payload['source_rank']), ranks_tuple))
        gloo_node_groups.sort()

        if gloo_node_groups:
            if not dist.is_gloo_available():
                raise RuntimeError(
                    'HostEmbedding distributed CPU offload requires /dev/shm sharing or PyTorch Gloo support.')
            created_groups = []
            my_gloo_group = None
            for _, group_ranks in gloo_node_groups:
                group = dist.new_group(ranks=list(group_ranks), backend='gloo')
                created_groups.append(group)
                if rank in group_ranks:
                    my_gloo_group = group
            try:
                if my_gloo_group is not None and entries:
                    bcast_hosts: dict[int, HostEmbedding] = {}
                    for entry in entries:
                        table_idx = int(entry['table_idx'])
                        fqn = str(entry['fqn'])
                        ple_emb, ngram_mod = target_by_fqn[fqn]
                        if table_idx in bcast_hosts:
                            if not is_source_rank:
                                ple_emb.ngram_embedding = bcast_hosts[table_idx]
                            continue
                        shape = tuple(entry['shape'])
                        dtype = _dtype_from_name(str(entry['dtype']))
                        if is_source_rank:
                            host_emb = ple_emb.ngram_embedding
                            buf = host_emb.weight.detach().to('cpu').contiguous()
                        else:
                            buf = torch.empty(shape, dtype=dtype, device='cpu')
                        flat = buf.view(-1)
                        total = flat.numel()
                        for start in range(0, total, _GLOO_BROADCAST_CHUNK_ELEMS):
                            end = min(start + _GLOO_BROADCAST_CHUNK_ELEMS, total)
                            dist.broadcast(flat[start:end], src=local_source_rank, group=my_gloo_group)
                        if not is_source_rank:
                            padding_idx = getattr(ngram_mod, 'padding_idx', None)
                            host_emb = cls._from_weight(buf, padding_idx=padding_idx)
                            ple_emb.ngram_embedding = host_emb
                        bcast_hosts[table_idx] = ple_emb.ngram_embedding
            finally:
                for group in created_groups:
                    dist.destroy_process_group(group)

        return len(entries)

    def collect_host_state(self, prefix=''):
        return {f'{prefix}weight': self.weight.detach()}

    def load_host_state(self, state_dict, prefix=''):
        key = f'{prefix}weight'
        if key not in state_dict:
            raise ValueError(f'Full checkpoint is missing host embedding {key!r}.')
        self.load_state_dict({'weight': state_dict.pop(key)})

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        key = prefix + 'weight'
        if key in state_dict:
            weight = state_dict.pop(key)
            if weight.shape != self.weight.shape or weight.dtype != self.weight.dtype:
                error_msgs.append(f'{key}: host embedding checkpoint shape or dtype does not match.')
            else:
                # Rebind immutable CPU storage rather than copying a huge table into each rank's old mapping.
                self._embedding.weight = nn.Parameter(weight.detach().to('cpu'), requires_grad=False)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)
