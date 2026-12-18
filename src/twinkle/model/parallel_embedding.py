# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import re
import torch
import torch.distributed as dist
import torch.nn.functional as F
from dataclasses import dataclass
from torch import nn
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Set, Tuple

from twinkle.utils import Platform, get_logger, torch_util

logger = get_logger()

DEFAULT_PARALLEL_EMBEDDING_PATTERNS: tuple[str, ...] = (
    r'(?:^|\.)engram\.embed$',
    r'(?:^|\.)ple\.ngram_embedding$',
    r'(?:^|\.)ple_embedding\.ngram_embedding$',
)
DEFAULT_MIN_PARALLEL_EMBEDDING_BYTES = 1 << 30  # 1 GiB
DEFAULT_TRANSFER_CHUNK_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_HBM_SAFETY_MARGIN_BYTES = 1 << 30  # 1 GiB
_GIB = float(1 << 30)


@dataclass
class EmbeddingParallelConfig:
    """Configuration for row/vocab-sharded frozen parallel embeddings under Native FSDP2."""

    enabled: bool | Literal['auto'] = 'auto'
    min_param_bytes: int = DEFAULT_MIN_PARALLEL_EMBEDDING_BYTES
    module_name_patterns: tuple[str, ...] = DEFAULT_PARALLEL_EMBEDDING_PATTERNS
    transfer_chunk_bytes: int = DEFAULT_TRANSFER_CHUNK_BYTES
    check_hbm_budget: bool = True
    hbm_safety_margin_bytes: int = DEFAULT_HBM_SAFETY_MARGIN_BYTES


def parse_embedding_parallel_config(raw: Any) -> EmbeddingParallelConfig:
    """Parse ``fsdp_config['embedding_parallel']`` into a validated config."""
    cfg = EmbeddingParallelConfig()
    if raw is None:
        return cfg
    if isinstance(raw, EmbeddingParallelConfig):
        return raw
    if isinstance(raw, bool):
        cfg.enabled = raw
        return cfg
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val == 'auto':
            cfg.enabled = 'auto'
            return cfg
        if val in ('1', 'true', 'yes', 'on'):
            cfg.enabled = True
            return cfg
        if val in ('0', 'false', 'no', 'off'):
            cfg.enabled = False
            return cfg
        raise ValueError(f'Unsupported embedding_parallel string value: {raw!r}')
    if not isinstance(raw, Mapping):
        raise TypeError(f'embedding_parallel config must be a mapping, bool, or "auto", got {type(raw).__name__}.')

    for key, value in raw.items():
        if not hasattr(cfg, key):
            raise ValueError(f'Unknown embedding_parallel config key: {key!r}')
        if key == 'enabled':
            if isinstance(value, str):
                parsed = parse_embedding_parallel_config(value)
                value = parsed.enabled
            elif not isinstance(value, bool):
                raise ValueError(f'embedding_parallel.enabled must be bool or "auto", got {value!r}')
        elif key == 'module_name_patterns':
            if isinstance(value, str):
                value = (value, )
            else:
                value = tuple(str(p) for p in value)
        elif key in ('min_param_bytes', 'transfer_chunk_bytes', 'hbm_safety_margin_bytes'):
            value = int(value)
            if value < 0:
                raise ValueError(f'embedding_parallel.{key} must be >= 0, got {value}')
            if key == 'transfer_chunk_bytes' and value == 0:
                raise ValueError('embedding_parallel.transfer_chunk_bytes must be > 0')
        elif key == 'check_hbm_budget':
            value = bool(value)
        setattr(cfg, key, value)
    return cfg


def compute_embedding_row_partition(num_embeddings: int, world_size: int, rank: int) -> tuple[int, int]:
    """Return contiguous ``[row_start, row_end)`` owned by ``rank`` across ``world_size`` ranks.

    Handles ``num_embeddings`` not divisible by ``world_size`` (for example DeepSeek-V4.1's
    384,006,168 and 384,016,682 Engram tables across 32 dies) as well as ``num_embeddings < world_size``.
    """
    if num_embeddings < 0:
        raise ValueError(f'num_embeddings must be >= 0, got {num_embeddings}')
    if world_size <= 0:
        raise ValueError(f'world_size must be > 0, got {world_size}')
    if rank < 0 or rank >= world_size:
        raise ValueError(f'rank must be in [0, {world_size}), got {rank}')
    base, rem = divmod(num_embeddings, world_size)
    local_rows = base + (1 if rank < rem else 0)
    row_start = rank * base + min(rank, rem)
    return row_start, row_start + local_rows


def _is_gloo_group(group: dist.ProcessGroup) -> bool:
    try:
        return str(dist.get_backend(group)).lower() == 'gloo'
    except Exception:
        return False


def _gloo_all_to_all_single(
    group: dist.ProcessGroup,
    send_tensor: torch.Tensor,
    all_counts: list[list[int]],
    group_rank: int,
    trailing_shape: tuple[int, ...],
) -> torch.Tensor:
    """Deadlock-free deterministic P2P all-to-all fallback for PyTorch Gloo CPU groups."""
    world_size = len(all_counts)
    send_splits = all_counts[group_rank]
    recv_splits = [all_counts[src][group_rank] for src in range(world_size)]
    total_recv = sum(recv_splits)
    recv_tensor = torch.empty((total_recv, *trailing_shape), dtype=send_tensor.dtype, device=send_tensor.device)

    send_offsets = []
    off = 0
    for count in send_splits:
        send_offsets.append(off)
        off += count

    recv_offsets = []
    off = 0
    for count in recv_splits:
        recv_offsets.append(off)
        off += count

    # Copy local self-chunk first.
    self_count = send_splits[group_rank]
    if self_count > 0:
        s_off = send_offsets[group_rank]
        r_off = recv_offsets[group_rank]
        recv_tensor[r_off:r_off + self_count].copy_(send_tensor[s_off:s_off + self_count])

    # Iterate (src, dst) in identical global order on every rank to guarantee zero deadlock.
    for src in range(world_size):
        for dst in range(world_size):
            if src == dst:
                continue
            count = all_counts[src][dst]
            if count <= 0:
                continue
            if group_rank == src:
                s_off = send_offsets[dst]
                chunk = send_tensor[s_off:s_off + count].contiguous()
                dst_global = dist.get_global_rank(group, dst)
                dist.send(chunk, dst=dst_global, group=group)
            elif group_rank == dst:
                r_off = recv_offsets[src]
                buf = torch.empty((count, *trailing_shape), dtype=send_tensor.dtype, device=send_tensor.device)
                src_global = dist.get_global_rank(group, src)
                dist.recv(buf, src=src_global, group=group)
                recv_tensor[r_off:r_off + count].copy_(buf)
    return recv_tensor


def _all_to_all_variable(
    group: dist.ProcessGroup,
    send_tensor: torch.Tensor,
    all_counts: list[list[int]],
    group_rank: int,
    trailing_shape: tuple[int, ...],
) -> torch.Tensor:
    """Variable-split all-to-all across HCCL/NCCL (native) and Gloo CPU (P2P fallback)."""
    world_size = len(all_counts)
    if world_size == 1:
        return send_tensor.contiguous()
    if _is_gloo_group(group):
        return _gloo_all_to_all_single(group, send_tensor, all_counts, group_rank, trailing_shape)

    send_splits = all_counts[group_rank]
    recv_splits = [all_counts[src][group_rank] for src in range(world_size)]
    recv_tensor = torch.empty(
        (sum(recv_splits), *trailing_shape),
        dtype=send_tensor.dtype,
        device=send_tensor.device,
    )
    dist.all_to_all_single(
        recv_tensor,
        send_tensor.contiguous(),
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=group,
    )
    return recv_tensor


class ShardedParallelEmbedding(nn.Module):
    """Row/vocab-sharded frozen embedding lookup with zero full-table all-gather.

    Each rank owns only its contiguous ``[row_start, row_end)`` rows in ``self.weight``
    (``requires_grad=False``) and is added to FSDP2 ``ignored_params`` so ``pre_forward -> unshard``
    never materializes the full table. Forward uses token-routed variable-split all-to-all so
    FSDP2 data-parallel ranks with distinct ``input_ids`` and sequence lengths retrieve bit-exact
    embeddings while transferring only ``O(batch_tokens * embedding_dim)`` bytes.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        weight: torch.Tensor,
        group: dist.ProcessGroup,
        rank: int,
        world_size: int,
        row_start: int,
        row_end: int,
        padding_idx: int | None = None,
    ):
        super().__init__()
        if weight.requires_grad:
            raise ValueError('ShardedParallelEmbedding requires a frozen weight tensor (requires_grad=False).')
        expected_rows = row_end - row_start
        if tuple(weight.shape) != (expected_rows, embedding_dim):
            raise ValueError(f'ShardedParallelEmbedding weight shape {tuple(weight.shape)} does not match '
                             f'expected shard shape ({expected_rows}, {embedding_dim}).')
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.ep_rank = int(rank)
        self.ep_world_size = int(world_size)
        self.row_start = int(row_start)
        self.row_end = int(row_end)
        self.local_num_embeddings = int(expected_rows)
        self._group = group
        self.weight = nn.Parameter(weight, requires_grad=False)

    @classmethod
    def from_embedding(
        cls,
        embedding: nn.Embedding,
        *,
        group: dist.ProcessGroup,
        rank: int,
        world_size: int,
    ) -> ShardedParallelEmbedding:
        if embedding.weight.requires_grad:
            raise ValueError('ShardedParallelEmbedding only wraps frozen nn.Embedding modules.')
        num_embeddings = int(embedding.num_embeddings)
        embedding_dim = int(embedding.embedding_dim)
        row_start, row_end = compute_embedding_row_partition(num_embeddings, world_size, rank)
        local_rows = row_end - row_start
        if embedding.weight.is_meta:
            local_weight = torch.empty((local_rows, embedding_dim), dtype=embedding.weight.dtype, device='meta')
        else:
            local_weight = embedding.weight.detach().narrow(0, row_start, local_rows).contiguous().clone()
        return cls(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            weight=local_weight,
            group=group,
            rank=rank,
            world_size=world_size,
            row_start=row_start,
            row_end=row_end,
            padding_idx=embedding.padding_idx,
        )

    def _map_global_ids_to_owner_and_local(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base, rem = divmod(self.num_embeddings, self.ep_world_size)
        if rem == 0:
            owner = torch.div(ids, base, rounding_mode='floor')
            local_idx = ids - owner * base
            return owner, local_idx
        if base == 0:
            return ids, torch.zeros_like(ids)
        cut = rem * (base + 1)
        in_head = ids < cut
        head_owner = torch.div(ids, base + 1, rounding_mode='floor')
        tail_offset = (ids - cut).clamp_min(0)
        tail_owner = rem + torch.div(tail_offset, base, rounding_mode='floor')
        owner = torch.where(in_head, head_owner, tail_owner)
        head_local = ids - head_owner * (base + 1)
        tail_local = tail_offset - (tail_owner - rem) * base
        local_idx = torch.where(in_head, head_local, tail_local)
        return owner, local_idx

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        orig_device = input_ids.device
        weight_device = self.weight.device
        world_size = self.ep_world_size

        with torch.no_grad():
            flat_ids = input_ids.reshape(-1).to(device=weight_device, dtype=torch.long)
            n_local = flat_ids.numel()

            if self.padding_idx is not None:
                pad_mask = flat_ids == self.padding_idx
                safe_ids = flat_ids.masked_fill(pad_mask, 0)
            else:
                pad_mask = None
                safe_ids = flat_ids

            if n_local > 0:
                oob_mask = (safe_ids < 0) | (safe_ids >= self.num_embeddings)
                oob_count = oob_mask.sum(dtype=torch.int64)
                clamped = safe_ids.clamp(0, max(self.num_embeddings - 1, 0))
                owner, local_idx = self._map_global_ids_to_owner_and_local(clamped)
                order = torch.argsort(owner)
                sorted_local_idx = local_idx.index_select(0, order).contiguous()
                send_counts = torch.bincount(owner, minlength=world_size).to(dtype=torch.int64)
            else:
                oob_count = torch.zeros((), dtype=torch.int64, device=weight_device)
                order = torch.empty((0, ), dtype=torch.long, device=weight_device)
                sorted_local_idx = torch.empty((0, ), dtype=torch.long, device=weight_device)
                send_counts = torch.zeros((world_size, ), dtype=torch.int64, device=weight_device)

            if world_size == 1:
                if int(oob_count.item()) > 0:
                    raise IndexError(f'ShardedParallelEmbedding index out of range for num_embeddings='
                                     f'{self.num_embeddings}.')
                out = F.embedding(sorted_local_idx, self.weight) if n_local > 0 else torch.empty(
                    (0, self.embedding_dim), dtype=self.weight.dtype, device=weight_device)
                if n_local > 0:
                    restored = torch.empty_like(out)
                    restored.index_copy_(0, order, out)
                    out = restored
                if pad_mask is not None and n_local > 0:
                    out.masked_fill_(pad_mask.unsqueeze(-1), 0)
                return out.view(*orig_shape, self.embedding_dim).to(device=orig_device)

            # Pack per-rank send counts + OOB flag in a single collective to avoid extra device syncs.
            packed_counts = torch.cat([send_counts, oob_count.view(1)], dim=0).contiguous()
            gathered_counts = torch.empty((world_size * (world_size + 1), ), dtype=torch.int64, device=weight_device)
            dist.all_gather_into_tensor(gathered_counts, packed_counts, group=self._group)
            torch_util.synchronize()
            counts_cpu = gathered_counts.view(world_size, world_size + 1).to('cpu').tolist()

            if any(row[world_size] > 0 for row in counts_cpu):
                raise IndexError(f'ShardedParallelEmbedding index out of range for num_embeddings='
                                 f'{self.num_embeddings}.')

            all_send_counts = [row[:world_size] for row in counts_cpu]
            recv_local_idx = _all_to_all_variable(
                self._group,
                sorted_local_idx,
                all_send_counts,
                self.ep_rank,
                (),
            )
            if recv_local_idx.numel() > 0:
                fetched = F.embedding(recv_local_idx, self.weight).contiguous()
            else:
                fetched = torch.empty((0, self.embedding_dim), dtype=self.weight.dtype, device=weight_device)

            # Transpose count matrix for return all-to-all (owner -> requester).
            return_counts = [[all_send_counts[dst][src] for dst in range(world_size)] for src in range(world_size)]
            recv_emb = _all_to_all_variable(
                self._group,
                fetched,
                return_counts,
                self.ep_rank,
                (self.embedding_dim, ),
            )
            out = torch.empty((n_local, self.embedding_dim), dtype=self.weight.dtype, device=weight_device)
            if n_local > 0:
                out.index_copy_(0, order, recv_emb)
            if pad_mask is not None and n_local > 0:
                out.masked_fill_(pad_mask.unsqueeze(-1), 0)
            return out.view(*orig_shape, self.embedding_dim).to(device=orig_device)

    def gather_full_weight(self) -> torch.Tensor:
        """All-gather sharded rows back onto CPU as ``[num_embeddings, embedding_dim]``."""
        local_w = self.weight.detach().contiguous()
        world_size = self.ep_world_size
        if world_size == 1:
            return local_w.cpu()
        max_rows = (self.num_embeddings + world_size - 1) // world_size
        pad_rows = max_rows - local_w.size(0)
        comm_device = local_w.device if _is_gloo_group(self._group) else torch.device(Platform.get_local_device())
        if pad_rows > 0:
            padded = torch.zeros((max_rows, self.embedding_dim), dtype=local_w.dtype, device=comm_device)
            if local_w.size(0) > 0:
                padded[:local_w.size(0)].copy_(local_w.to(device=comm_device))
        else:
            padded = local_w.to(device=comm_device)
        gathered = [torch.empty_like(padded) for _ in range(world_size)]
        dist.all_gather(gathered, padded, group=self._group)
        parts = []
        for rank_idx in range(world_size):
            r_start, r_end = compute_embedding_row_partition(self.num_embeddings, world_size, rank_idx)
            parts.append(gathered[rank_idx][:r_end - r_start].cpu())
        return torch.cat(parts, dim=0)

    def load_local_slice(self, full_weight: torch.Tensor) -> None:
        """Load this rank's contiguous row slice from a full weight tensor without full device copy."""
        if tuple(full_weight.shape) != (self.num_embeddings, self.embedding_dim):
            raise ValueError(f'ShardedParallelEmbedding expects full shape ({self.num_embeddings}, '
                             f'{self.embedding_dim}), got {tuple(full_weight.shape)}.')
        local_slice = full_weight.detach().narrow(0, self.row_start, self.local_num_embeddings).contiguous()
        target_device = self.weight.device
        target_dtype = self.weight.dtype
        if self.weight.is_meta:
            self.weight = nn.Parameter(local_slice.to(dtype=target_dtype), requires_grad=False)
        else:
            with torch.no_grad():
                self.weight.copy_(local_slice.to(device=target_device, dtype=target_dtype))

    @staticmethod
    def load_sharded_state(
        model: nn.Module,
        state_dict: Mapping[str, torch.Tensor],
        *,
        transfer_chunk_bytes: int = DEFAULT_TRANSFER_CHUNK_BYTES,
    ) -> tuple[dict, set[str]]:
        """Restore sharded embeddings directly from full CPU weights and strip them from ``state_dict``.

        Returns ``(remaining_state_dict, handled_keys)`` so callers running strict DCP loading can
        ignore only the sharded embedding keys already restored here.
        """
        remaining = dict(state_dict)
        handled_keys: set[str] = set()
        is_dist = dist.is_available() and dist.is_initialized()
        for name, module in model.named_modules():
            if not isinstance(module, ShardedParallelEmbedding):
                continue
            key = f'{name}.weight' if name else 'weight'
            if key in remaining:
                full_tensor = remaining.pop(key)
                if not is_dist or module.ep_world_size == 1:
                    module.load_local_slice(full_tensor)
                    handled_keys.add(key)
                    continue
                # Rank 0 (or every rank holding the key) slices locally if present on all ranks;
                # if only rank 0 holds it in DCP broadcast_from_rank0 mode, scatter chunked slices.
                has_local = True
            else:
                full_tensor = None
                has_local = False

            if not is_dist or module.ep_world_size == 1:
                continue

            flags = [None] * module.ep_world_size
            dist.all_gather_object(flags, has_local, group=module._group)
            if all(flags):
                module.load_local_slice(full_tensor)
                handled_keys.add(key)
            elif any(flags):
                src_group_rank = flags.index(True)
                src_global_rank = dist.get_global_rank(module._group, src_group_rank)
                _scatter_full_weight_across_group(
                    module,
                    full_tensor,
                    src_group_rank=src_group_rank,
                    src_global_rank=src_global_rank,
                    transfer_chunk_bytes=transfer_chunk_bytes,
                )
                handled_keys.add(key)
        return remaining, handled_keys


def _scatter_full_weight_across_group(
    module: ShardedParallelEmbedding,
    full_tensor: torch.Tensor | None,
    *,
    src_group_rank: int,
    src_global_rank: int,
    transfer_chunk_bytes: int,
) -> None:
    """Chunked P2P scatter of ``full_tensor`` from ``src_group_rank`` to all ranks in ``module._group``."""
    device = module.weight.device
    comm_device = device if _is_gloo_group(module._group) else torch.device(Platform.get_local_device())
    dtype = module.weight.dtype
    row_bytes = max(module.embedding_dim * module.weight.element_size(), 1)
    chunk_rows = max(1, transfer_chunk_bytes // row_bytes)

    if module.ep_rank == src_group_rank:
        if full_tensor is None:
            raise RuntimeError('Source rank missing full tensor during sharded embedding load.')
        full_cpu = full_tensor.detach()
        for dst_rank in range(module.ep_world_size):
            r_start, r_end = compute_embedding_row_partition(module.num_embeddings, module.ep_world_size, dst_rank)
            n_rows = r_end - r_start
            dst_global = dist.get_global_rank(module._group, dst_rank)
            for off in range(0, n_rows, chunk_rows):
                cnt = min(chunk_rows, n_rows - off)
                if dst_rank == src_group_rank:
                    chunk = full_cpu.narrow(0, r_start + off, cnt).contiguous().to(device=device, dtype=dtype)
                    with torch.no_grad():
                        module.weight.narrow(0, off, cnt).copy_(chunk)
                else:
                    chunk = full_cpu.narrow(0, r_start + off, cnt).contiguous().to(device=comm_device, dtype=dtype)
                    dist.send(chunk, dst=dst_global, group=module._group)
                del chunk
    else:
        n_rows = module.local_num_embeddings
        for off in range(0, n_rows, chunk_rows):
            cnt = min(chunk_rows, n_rows - off)
            buf = torch.empty((cnt, module.embedding_dim), dtype=dtype, device=comm_device)
            dist.recv(buf, src=src_global_rank, group=module._group)
            with torch.no_grad():
                module.weight.narrow(0, off, cnt).copy_(buf.to(device=device))
            del buf


def _compile_patterns(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in patterns)


def _count_param_occurrences(model: nn.Module) -> dict[int, int]:
    counts: dict[int, int] = {}
    for _, param in model.named_parameters(remove_duplicate=False):
        pid = id(param)
        counts[pid] = counts.get(pid, 0) + 1
    return counts


def _embedding_param_bytes(embedding: nn.Embedding) -> int:
    weight = embedding.weight
    return int(weight.numel()) * int(weight.element_size())


def find_parallel_embedding_targets(
    model: nn.Module,
    config: EmbeddingParallelConfig,
) -> tuple[list[tuple[str, nn.Embedding]], list[tuple[str, nn.Embedding, str]]]:
    """Identify eligible frozen embeddings and skipped oversized embeddings.

    Returns ``(eligible, skipped_oversized)`` where each skipped entry records
    ``(fqn, embedding, reason)`` for fail-fast HBM diagnostics.
    """
    from twinkle.model.host_embedding import HostEmbedding

    compiled = _compile_patterns(config.module_name_patterns)
    param_counts = _count_param_occurrences(model)
    eligible: list[tuple[str, nn.Embedding]] = []
    skipped_oversized: list[tuple[str, nn.Embedding, str]] = []

    for fqn, module in model.named_modules():
        if isinstance(module, (HostEmbedding, ShardedParallelEmbedding)):
            continue
        if not isinstance(module, nn.Embedding):
            continue
        if not any(pat.search(fqn) for pat in compiled):
            continue
        full_bytes = _embedding_param_bytes(module)
        if full_bytes < config.min_param_bytes:
            continue
        if param_counts.get(id(module.weight), 0) > 1:
            skipped_oversized.append((fqn, module, 'weight is tied/shared with another parameter'))
            continue
        if module.weight.requires_grad:
            skipped_oversized.append((fqn, module, 'weight has requires_grad=True (unfrozen)'))
            continue
        eligible.append((fqn, module))
    return eligible, skipped_oversized


def _set_submodule(root: nn.Module, fqn: str, new_module: nn.Module) -> None:
    if '.' in fqn:
        parent_fqn, attr = fqn.rsplit('.', 1)
        parent = root.get_submodule(parent_fqn)
    else:
        parent = root
        attr = fqn
    setattr(parent, attr, new_module)


def _build_rank_to_fsdp_rank(fsdp_mesh: Any) -> dict[int, int]:
    mesh = fsdp_mesh.mesh
    if hasattr(mesh, 'detach'):
        mesh = mesh.detach().cpu().numpy()
    return {int(global_rank): idx for idx, global_rank in enumerate(mesh.flatten().tolist())}


def apply_embedding_parallel(
    model: nn.Module,
    *,
    fsdp_mesh: Any,
    config: EmbeddingParallelConfig,
) -> tuple[dict[str, dict[str, Any]], set[nn.Parameter]]:
    """Replace eligible oversized frozen embeddings with ``ShardedParallelEmbedding``.

    Returns ``(specs_by_param_name, ignored_params)`` so Native FSDP2 excludes their weights
    from ``fully_shard`` and streams only per-rank shards in ``_broadcast_sharded_state_dict``.
    """
    if config.enabled is False or fsdp_mesh is None:
        return {}, set()
    world_size = int(fsdp_mesh.size())
    if world_size <= 1:
        return {}, set()

    eligible, _ = find_parallel_embedding_targets(model, config)
    if not eligible:
        return {}, set()

    group = fsdp_mesh.get_group()
    emb_rank = int(fsdp_mesh.get_local_rank())
    rank_to_emb_rank = _build_rank_to_fsdp_rank(fsdp_mesh)

    specs: dict[str, dict[str, Any]] = {}
    ignored_params: set[nn.Parameter] = set()
    for fqn, emb in eligible:
        sharded = ShardedParallelEmbedding.from_embedding(
            emb,
            group=group,
            rank=emb_rank,
            world_size=world_size,
        )
        _set_submodule(model, fqn, sharded)
        param_name = f'{fqn}.weight' if fqn else 'weight'
        ignored_params.add(sharded.weight)
        specs[param_name] = {
            'module_fqn': fqn,
            'module': sharded,
            'num_embeddings': sharded.num_embeddings,
            'embedding_dim': sharded.embedding_dim,
            'row_start': sharded.row_start,
            'row_end': sharded.row_end,
            'local_num_embeddings': sharded.local_num_embeddings,
            'world_size': world_size,
            'rank_to_emb_rank': rank_to_emb_rank,
            'transfer_chunk_bytes': config.transfer_chunk_bytes,
            'dtype': sharded.weight.dtype,
            'element_size': sharded.weight.element_size(),
        }
        full_gib = (sharded.num_embeddings * sharded.embedding_dim * sharded.weight.element_size()) / _GIB
        local_gib = (sharded.local_num_embeddings * sharded.embedding_dim * sharded.weight.element_size()) / _GIB
        logger.info(
            'EmbeddingParallel enabled for %s: full=[%d, %d] (%.2f GiB) -> '
            'rank %d/%d local=[%d, %d] (%.2f GiB, no FSDP2 all-gather)',
            param_name,
            sharded.num_embeddings,
            sharded.embedding_dim,
            full_gib,
            emb_rank,
            world_size,
            sharded.local_num_embeddings,
            sharded.embedding_dim,
            local_gib,
        )
    return specs, ignored_params


def collect_oversized_cpu_embedding_keys(model: nn.Module, config: EmbeddingParallelConfig) -> set[str]:
    """Return weight keys of already-CPU frozen oversized embeddings to avoid redundant RAM clones."""
    if config.enabled is False:
        return set()
    eligible, _ = find_parallel_embedding_targets(model, config)
    keys: set[str] = set()
    for fqn, emb in eligible:
        if not emb.weight.is_meta and emb.weight.device.type == 'cpu':
            keys.add(f'{fqn}.weight' if fqn else 'weight')
    return keys


def check_parallel_embedding_hbm_budget(
    model: nn.Module,
    parallel_specs: Mapping[str, Mapping[str, Any]],
    *,
    fsdp_mesh: Any,
    config: EmbeddingParallelConfig,
    mem_info_fn: Callable[[], tuple[int, int] | None] | None = None,
) -> None:
    """Fail fast before shard loading / forward when local free HBM cannot fit embedding shards.

    Synchronizes failures across ``fsdp_mesh`` so all ranks raise cleanly instead of deadlocking
    on subsequent collectives when a single rank has external HBM contention.
    """
    if not config.check_hbm_budget:
        return

    query_mem = mem_info_fn if mem_info_fn is not None else Platform.mem_get_info
    mem_info = query_mem()
    local_error: str | None = None

    if mem_info is not None:
        free_bytes, total_bytes = int(mem_info[0]), int(mem_info[1])
        rank_label = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

        # 1. Check sharded parallel embeddings: total local shards + single chunk staging + safety margin.
        if parallel_specs:
            shard_bytes_list = [
                int(spec['local_num_embeddings']) * int(spec['embedding_dim']) * int(spec['element_size'])
                for spec in parallel_specs.values()
            ]
            total_shard_bytes = sum(shard_bytes_list)
            max_shard_bytes = max(shard_bytes_list)
            staging_bytes = min(max_shard_bytes, int(config.transfer_chunk_bytes))
            required_bytes = total_shard_bytes + staging_bytes + int(config.hbm_safety_margin_bytes)
            if required_bytes > free_bytes:
                world_size = next(iter(parallel_specs.values()))['world_size']
                local_error = (
                    f'rank {rank_label}: EmbeddingParallel shard budget exceeds current free HBM '
                    f'(required={required_bytes / _GIB:.2f} GiB = {len(parallel_specs)} table shard(s) '
                    f'{total_shard_bytes / _GIB:.2f} GiB [max single shard {max_shard_bytes / _GIB:.2f} GiB] + '
                    f'chunk staging {staging_bytes / _GIB:.2f} GiB + safety margin '
                    f'{config.hbm_safety_margin_bytes / _GIB:.2f} GiB, '
                    f'available free HBM={free_bytes / _GIB:.2f} / {total_bytes / _GIB:.2f} GiB, '
                    f'world_size={world_size}). '
                    'Check for external NPU/GPU memory occupancy on this die, increase world_size, '
                    'or offload frozen embeddings with HostEmbedding.')

        # 2. Check un-parallelized oversized Engram/PLE embeddings that FSDP2 would full-materialize.
        if local_error is None:
            eligible_unsharded, skipped_oversized = find_parallel_embedding_targets(model, config)
            unsharded_entries = [(fqn, emb, 'embedding_parallel disabled or world_size==1')
                                 for fqn, emb in eligible_unsharded] + skipped_oversized
            for fqn, emb, reason in unsharded_entries:
                full_bytes = _embedding_param_bytes(emb)
                required_full = full_bytes + int(config.hbm_safety_margin_bytes)
                if required_full > free_bytes:
                    local_error = (
                        f'rank {rank_label}: un-parallelized oversized embedding {fqn!r} requires '
                        f'{full_bytes / _GIB:.2f} GiB (+ {config.hbm_safety_margin_bytes / _GIB:.2f} GiB margin = '
                        f'{required_full / _GIB:.2f} GiB) on full unshard/materialization, exceeding local free HBM '
                        f'{free_bytes / _GIB:.2f} / {total_bytes / _GIB:.2f} GiB ({reason}). '
                        'Freeze the embedding table (LoRA) and keep fsdp_config["embedding_parallel"] enabled '
                        'with sufficient world_size so each rank holds only its row shard.')
                    break

    if fsdp_mesh is not None and dist.is_available() and dist.is_initialized():
        group = fsdp_mesh.get_group()
        errors: list[str | None] = [None] * int(fsdp_mesh.size())
        dist.all_gather_object(errors, local_error, group=group)
        failing = [err for err in errors if err is not None]
        if failing:
            raise RuntimeError(
                'Startup HBM preflight failed for oversized embedding placement before forward/unshard:\n- '
                + '\n- '.join(failing))
    elif local_error is not None:
        raise RuntimeError(
            f'Startup HBM preflight failed for oversized embedding placement before forward/unshard: {local_error}')


def scatter_parallel_embedding_tensor(
    param_name: str,
    full_tensor: torch.Tensor | None,
    spec: Mapping[str, Any],
    *,
    device_type: str,
    dtype: torch.dtype,
    rank: int,
    local_source_rank: int,
    local_ranks: list[int],
) -> torch.Tensor:
    """Chunked shard-only P2P scatter from node-local CPU source to each local rank's device shard.

    Keeps ``full_tensor`` on CPU at ``local_source_rank`` and streams at most
    ``spec['transfer_chunk_bytes']`` (default 256 MiB) per step so no rank ever allocates the
    full embedding table on accelerator HBM.
    """
    is_source_rank = (rank == local_source_rank)
    num_embeddings = int(spec['num_embeddings'])
    embedding_dim = int(spec['embedding_dim'])
    emb_world_size = int(spec['world_size'])
    rank_to_emb_rank = spec['rank_to_emb_rank']
    transfer_chunk_bytes = int(spec.get('transfer_chunk_bytes', DEFAULT_TRANSFER_CHUNK_BYTES))

    my_emb_rank = rank_to_emb_rank[rank]
    my_start, my_end = compute_embedding_row_partition(num_embeddings, emb_world_size, my_emb_rank)
    my_rows = my_end - my_start
    local_tensor = torch.empty((my_rows, embedding_dim), device=device_type, dtype=dtype)
    row_bytes = max(embedding_dim * local_tensor.element_size(), 1)
    chunk_rows = max(1, transfer_chunk_bytes // row_bytes)

    if is_source_rank:
        if full_tensor is None:
            raise RuntimeError(
                f"Local source rank {local_source_rank} is missing full tensor for parallel embedding '{param_name}'.")
        if tuple(full_tensor.shape) != (num_embeddings, embedding_dim):
            raise RuntimeError(f"Parallel embedding '{param_name}' expects full shape "
                               f'({num_embeddings}, {embedding_dim}), got {tuple(full_tensor.shape)}.')
        for target_rank in local_ranks:
            if target_rank not in rank_to_emb_rank:
                raise RuntimeError(f'Missing embedding-parallel rank mapping for global rank {target_rank}.')
            t_start, t_end = compute_embedding_row_partition(num_embeddings, emb_world_size,
                                                             rank_to_emb_rank[target_rank])
            t_rows = t_end - t_start
            for off in range(0, t_rows, chunk_rows):
                cnt = min(chunk_rows, t_rows - off)
                chunk = full_tensor.narrow(0, t_start + off, cnt).contiguous().to(device=device_type, dtype=dtype)
                if target_rank == rank:
                    local_tensor.narrow(0, off, cnt).copy_(chunk)
                else:
                    dist.send(chunk, dst=target_rank)
                del chunk
    else:
        for off in range(0, my_rows, chunk_rows):
            cnt = min(chunk_rows, my_rows - off)
            buf = torch.empty((cnt, embedding_dim), device=device_type, dtype=dtype)
            dist.recv(buf, src=local_source_rank)
            local_tensor.narrow(0, off, cnt).copy_(buf)
            del buf
    return local_tensor
