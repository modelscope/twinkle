# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import os
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Union

from .platforms import Platform

# Parallel-spec string vocabulary for DeviceMesh.parse_spec / from_spec: each size key maps to a
# from_sizes keyword, and 'sp' is the Megatron sequence-parallel boolean flag (a bare key, no size).
# Separators between tokens are ignored, so 'dp2tp2' and 'dp2_tp2' parse identically.
_SPEC_SIZE_KEYS = {
    'dp': 'dp_size',
    'fsdp': 'fsdp_size',
    'tp': 'tp_size',
    'pp': 'pp_size',
    'cp': 'cp_size',
    'ep': 'ep_size',
    'etp': 'etp_size',
    'epfsdp': 'ep_fsdp_size',
    'vpp': 'vpp_size',
    'ul': 'ulysses_size',
}
_SPEC_FLAG_KEYS = {'sp': 'sequence_parallel'}
_SPEC_SEPARATORS = '_-,. \t'


@dataclass
class DeviceMesh:
    """
    - dp: Data Parallel
    - fsdp: Fully Sharded Data Parallel
    - tp: Tensor Parallel
    - pp: Pipeline Parallel
    - ulysses: ulysses sequence parallel
    - sequence_parallel: megatron sequence parallel
    - cp: Context Parallel
    - ep: Expert Parallel
    - vpp: Virtual Pipeline Parallel

    Examples:
        # 8 GPUs: fsdp=4, dp=2
        mesh = DeviceMesh.from_sizes(fsdp_size=4, dp_size=2)

        # 16 GPUs: dp=2, cp=2, tp=2, pp=2
        mesh = DeviceMesh.from_sizes(dp_size=2, cp_size=2, tp_size=2, pp_size=2)
    """
    mesh: np.ndarray
    mesh_dim_names: Optional[tuple[str, ...]]
    ep_size: Optional[int] = None
    etp_size: Optional[int] = None
    ep_fsdp_size: Optional[int] = None
    # megatron only
    vpp_size: Optional[int] = None
    # transformers only
    ulysses_size: Optional[int] = None
    # megatron only
    sequence_parallel: bool = False
    device_type: Optional[str] = None

    @staticmethod
    def from_sizes(*,
                   world_size: int = 1,
                   dp_size: int = 1,
                   fsdp_size: int = None,
                   tp_size: int = None,
                   pp_size: int = None,
                   ulysses_size: int = None,
                   cp_size: int = None,
                   ep_size: int = None,
                   etp_size: int = 1,
                   ep_fsdp_size: int = None,
                   vpp_size: int = None,
                   device_type: Optional[str] = None,
                   sequence_parallel: bool = False) -> 'DeviceMesh':
        """Create a default device mesh from the given sizes.

        Args:
            world_size: The global world size, can be referenced from other sizes
            dp_size: The data parallel size
            fsdp_size: The fsdp2 parallel size
            tp_size: The tensor parallel size
            pp_size: The pipeline parallel size
            ulysses_size: The ulysses parallel size
            cp_size: The context parallel size
            ep_size: The expert parallel size
            etp_size: The expert tensor parallel size
            ep_fsdp_size: The expert FSDP parallel size, auto-computed as world_size // ep_size if not provided
            vpp_size: The virtual pipeline parallel size
            device_type: The device type, auto-detected from the current platform if not provided
            sequence_parallel: Use sequence parallel or not, default false
        Returns:
            The device mesh instance
        """

        origin_world_size = world_size
        # world_size-only callers (the launcher's rank count, no declared split) leave every axis
        # at its default; dp is then the residual axis -- the default dp of 1 would try to
        # reshape N ranks into a 1-slot mesh and crash.
        other_axes = (fsdp_size, pp_size, cp_size, tp_size, ep_size, etp_size)
        if dp_size == 1 and origin_world_size > 1 and all(size is None or size == 1 for size in other_axes):
            dp_size = origin_world_size
        mesh_dim_names = []
        mesh_dim_sizes = []
        if fsdp_size is not None:
            mesh_dim_sizes.append(fsdp_size)
            mesh_dim_names.append('fsdp')
            if origin_world_size == 1:
                world_size *= fsdp_size
        if pp_size is not None:
            mesh_dim_sizes.append(pp_size)
            mesh_dim_names.append('pp')
            if origin_world_size == 1:
                world_size *= pp_size
        if dp_size is not None:
            mesh_dim_names.append('dp')
            if origin_world_size == 1:
                world_size *= dp_size
            mesh_dim_sizes.append(dp_size)
        else:
            mesh_dim_sizes.append(-1)
        if cp_size is not None:
            mesh_dim_sizes.append(cp_size)
            mesh_dim_names.append('cp')
            if origin_world_size == 1:
                world_size *= cp_size
        if tp_size is not None:
            mesh_dim_sizes.append(tp_size)
            mesh_dim_names.append('tp')
            if origin_world_size == 1:
                world_size *= tp_size
        if ep_size is not None and ep_size > 1 and ep_fsdp_size is None:
            ep_fsdp_size = world_size // ep_size
        # Fail with an actionable message BEFORE the reshape: a layout whose declared axes do not
        # tile world_size (e.g. parallel_spec fsdp2 with nproc_per_node=4) otherwise dies as a bare
        # numpy "cannot reshape array of size 4 into shape (2,1)", preempting every caller's own
        # size guard (swift build_dp_mesh's "implies N ranks but nproc_per_node=M" never runs).
        known_prod = 1
        for size in mesh_dim_sizes:
            if size != -1:
                known_prod *= size
        residual = -1 in mesh_dim_sizes
        if (residual and (known_prod <= 0 or world_size % known_prod != 0)) or (
                not residual and known_prod != world_size):
            layout = dict(zip(mesh_dim_names, mesh_dim_sizes))
            raise ValueError(
                f'parallel layout {layout} does not tile world_size={world_size} '
                f'(declared axes imply {known_prod} ranks{" with a residual axis" if residual else ""}); '
                'size the ranks (nproc_per_node / world_size) or the layout so they agree.')
        return DeviceMesh(
            device_type=device_type,
            mesh=np.arange(world_size).reshape(mesh_dim_sizes),
            mesh_dim_names=tuple(mesh_dim_names),
            vpp_size=vpp_size,
            ep_size=ep_size,
            etp_size=etp_size,
            ep_fsdp_size=ep_fsdp_size,
            ulysses_size=ulysses_size,
            sequence_parallel=sequence_parallel,
        )

    @staticmethod
    def parse_spec(spec: str) -> Dict[str, object]:
        """Parse a parallel-layout string into ``from_sizes`` keyword arguments.

        The grammar is a concatenation of ``key`` + ``size`` tokens, e.g. ``dp4tp2pp2`` or
        ``dp2_cp2_tp2`` (the separators ``_ - , .`` and whitespace are ignored). Every size key takes a
        positive integer; ``sp`` is a bare boolean flag (Megatron sequence parallelism) and rejects a
        size. Parsing is strict -- an unknown key, a repeated key, a missing or non-positive size, or a
        size attached to ``sp`` raises ``ValueError`` instead of being silently dropped.

        The returned dict never contains ``world_size``: the caller either passes it explicitly to
        :meth:`from_spec` or lets :meth:`from_sizes` infer it from the mesh dimensions. So
        ``from_sizes(**DeviceMesh.parse_spec(s))`` is exactly equivalent to spelling the sizes out.
        """
        import re
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError('parallel spec must be a non-empty string.')
        text = spec.strip().lower()
        token_re = re.compile(r'([a-z]+)(\d*)')
        kwargs: Dict[str, object] = {}
        pos, length = 0, len(text)
        while pos < length:
            char = text[pos]
            if char in _SPEC_SEPARATORS:
                pos += 1
                continue
            match = token_re.match(text, pos)
            if match is None or not match.group(1):
                raise ValueError(f'invalid parallel spec {spec!r}: unexpected character {char!r} at offset {pos}.')
            key, digits = match.group(1), match.group(2)
            pos = match.end()
            if key in _SPEC_FLAG_KEYS:
                if digits:
                    raise ValueError(f'invalid parallel spec {spec!r}: {key!r} is a boolean flag and takes no '
                                     f'size (got {digits!r}).')
                kwarg = _SPEC_FLAG_KEYS[key]
                if kwarg in kwargs:
                    raise ValueError(f'invalid parallel spec {spec!r}: duplicate key {key!r}.')
                kwargs[kwarg] = True
            elif key in _SPEC_SIZE_KEYS:
                if not digits:
                    raise ValueError(f'invalid parallel spec {spec!r}: size key {key!r} requires a positive '
                                     'integer (e.g. "tp2").')
                size = int(digits)
                if size <= 0:
                    raise ValueError(f'invalid parallel spec {spec!r}: size key {key!r} must be >= 1 (got {size}).')
                kwarg = _SPEC_SIZE_KEYS[key]
                if kwarg in kwargs:
                    raise ValueError(f'invalid parallel spec {spec!r}: duplicate key {key!r}.')
                kwargs[kwarg] = size
            else:
                raise ValueError(f'invalid parallel spec {spec!r}: unknown key {key!r}. Valid size keys are '
                                 f'{sorted(_SPEC_SIZE_KEYS)} plus the boolean flag {sorted(_SPEC_FLAG_KEYS)}.')
        if not kwargs:
            raise ValueError(f'invalid parallel spec {spec!r}: no parallel dimensions found.')
        return kwargs

    @staticmethod
    def from_spec(spec: str, *, world_size: Optional[int] = None,
                  device_type: Optional[str] = None) -> 'DeviceMesh':
        """Build a DeviceMesh from a parallel-layout string -- sugar over :meth:`from_sizes`.

        ``DeviceMesh.from_spec('dp2tp2pp2')`` equals ``DeviceMesh.from_sizes(dp_size=2, tp_size=2,
        pp_size=2)``. When ``world_size`` is omitted it is inferred from the mesh dimensions exactly as
        :meth:`from_sizes` does (the product of the real mesh dims; ulysses/ep/etp/vpp are attributes
        rather than rank dims, so they do not multiply into it). See :meth:`parse_spec` for the grammar.
        """
        kwargs = DeviceMesh.parse_spec(spec)
        if world_size is not None:
            kwargs['world_size'] = world_size
        if device_type is not None:
            kwargs['device_type'] = device_type
        return DeviceMesh.from_sizes(**kwargs)

    def __post_init__(self):
        if self.device_type is None:
            try:
                self.device_type = Platform.device_prefix()
            except Exception:
                self.device_type = 'cuda'

        if not isinstance(self.mesh, np.ndarray):
            self.mesh = np.array(self.mesh)

        valid_dim_names = {'dp', 'fsdp', 'tp', 'pp', 'cp', 'ep', 'ep_fsdp'}
        if self.mesh_dim_names is not None:
            if len(self.mesh_dim_names) != len(self.mesh.shape):
                raise ValueError(f'The shape of `mesh_dim_names`:({len(self.mesh_dim_names)}) '
                                 f'does not match the shape of `mesh`: ({len(self.mesh.shape)})')
        assert all([name in valid_dim_names for name in self.mesh_dim_names])

    def create_process_group(self, dims):
        """Create a process group by dims"""
        import torch.distributed as dist
        rank = dist.get_rank()
        coords = np.argwhere(self.mesh == rank)[0]
        slices = []
        for i, dim_name in enumerate(self.mesh_dim_names):
            if dim_name in dims:
                slices.append(slice(None))
            else:
                slices.append(coords[i])

        ranks = sorted(self.mesh[tuple(slices)].flatten().tolist())
        return dist.new_group(ranks=ranks)

    def get_dim_group(self, dims):
        import torch.distributed as dist
        if isinstance(dims, str):
            dims = (dims, )
        if len(dims) != 1:
            return self.create_process_group(dims)

        dim_name = dims[0]
        dim_idx = self._get_dim_index(dim_name)
        if dim_idx is None:
            raise ValueError(f"Dimension '{dim_name}' not found in mesh_dim_names")

        cache = getattr(self, '_dim_group_cache', {})
        if dim_name in cache:
            coord = self._get_coord()
            key = tuple(c for i, c in enumerate(coord) if i != dim_idx)
            return cache[dim_name][key]

        other_shape = [self.mesh.shape[i] for i in range(self.mesh.ndim) if i != dim_idx]
        group_map = {}
        for other_coord in product(*[range(s) for s in other_shape]):
            ranks = []
            for dim_val in range(self.mesh.shape[dim_idx]):
                full_coord = []
                other_iter = iter(other_coord)
                for i in range(self.mesh.ndim):
                    if i == dim_idx:
                        full_coord.append(dim_val)
                    else:
                        full_coord.append(next(other_iter))
                ranks.append(int(self.mesh[tuple(full_coord)]))
            group = dist.new_group(ranks=ranks)
            group_map[other_coord] = group

        cache[dim_name] = group_map
        setattr(self, '_dim_group_cache', cache)

        coord = self._get_coord()
        key = tuple(c for i, c in enumerate(coord) if i != dim_idx)
        return group_map[key]

    @property
    def order(self):
        """The order of the dimensions for megatron"""
        # TODO hard coded for now
        return 'tp-cp-ep-dp-pp'

    def to_torch_device_mesh(self):
        import torch
        return torch.distributed.DeviceMesh(self.device_type, self.mesh, mesh_dim_names=self.mesh_dim_names)

    def _get_coord(self) -> Optional[tuple[int, ...]]:
        rank = Platform.get_rank()
        coords = np.argwhere(self.mesh == rank)
        if len(coords) == 0:
            return None
        return tuple(coords[0])

    def _get_coord_for_rank(self, rank: int) -> Optional[tuple[int, ...]]:
        coords = np.argwhere(self.mesh == rank)
        if len(coords) == 0:
            return None
        return tuple(coords[0])

    def _get_dim_index(self, dim_name: str) -> Optional[int]:
        if self.mesh_dim_names is None:
            return None
        if dim_name not in self.mesh_dim_names:
            return None
        return self.mesh_dim_names.index(dim_name)

    def _has_dim(self, dim_name: str) -> bool:
        return self._get_dim_index(dim_name) is not None

    def _get_rank_for_dim(self, dim_name: str) -> Optional[int]:
        dim_idx = self._get_dim_index(dim_name)
        if dim_idx is None:
            return None
        coord = self._get_coord()
        if coord is not None:
            return coord[dim_idx]
        else:
            return None

    def _get_world_size_for_dim(self, dim_name: str) -> int:
        dim_idx = self._get_dim_index(dim_name)
        if dim_idx is None:
            return 0  # not valid
        return self.mesh.shape[dim_idx]

    @property
    def is_single_process(self) -> bool:
        return self.world_size == 1 and 'RANK' not in os.environ

    @property
    def dp_rank(self) -> Optional[int]:
        rank = self._get_rank_for_dim('dp')
        return rank

    @property
    def fsdp_rank(self) -> Optional[int]:
        return self._get_rank_for_dim('fsdp')

    @property
    def tp_rank(self) -> Optional[int]:
        return self._get_rank_for_dim('tp')

    @property
    def pp_rank(self) -> Optional[int]:
        return self._get_rank_for_dim('pp')

    @property
    def cp_rank(self) -> Optional[int]:
        return self._get_rank_for_dim('cp')

    @property
    def ep_rank(self) -> Optional[int]:
        return self._get_rank_for_dim('ep')

    @property
    def dp_world_size(self) -> int:
        return self._get_world_size_for_dim('dp')

    @property
    def fsdp_world_size(self) -> int:
        return self._get_world_size_for_dim('fsdp')

    @property
    def tp_world_size(self) -> int:
        return self._get_world_size_for_dim('tp')

    @property
    def pp_world_size(self) -> int:
        return self._get_world_size_for_dim('pp')

    @property
    def cp_world_size(self) -> int:
        return self._get_world_size_for_dim('cp')

    @property
    def ep_world_size(self) -> Optional[int]:
        return self._get_world_size_for_dim('ep')

    @property
    def etp_world_size(self) -> int:
        if self.etp_size is not None:
            return self.etp_size
        return self.tp_world_size or 1

    @property
    def world_size(self) -> int:
        return self.mesh.flatten().shape[0]

    @property
    def data_rank(self) -> Optional[int]:
        """Consider all dp/fsdp ranks, uses to determine how to distribute the data"""
        dp_rank = self.dp_rank
        fsdp_rank = self.fsdp_rank
        fsdp_world_size = self.fsdp_world_size

        data_rank = dp_rank
        if fsdp_world_size is not None and fsdp_world_size > 1:
            if dp_rank is not None and fsdp_rank is not None:
                data_rank = dp_rank * fsdp_world_size + fsdp_rank
            elif fsdp_rank is not None:
                data_rank = fsdp_rank

        # megatron dp_size=1
        if data_rank is None:
            data_rank = 0

        ulysses_size = self.ulysses_size or 1
        if data_rank is None:
            return None
        return data_rank // ulysses_size

    def get_data_rank_from_global_rank(self, global_rank: int) -> int:
        """Consider all dp/fsdp ranks and get the data rank of the global_rank,
        uses to determine how to distribute the data in driver"""
        coord = self._get_coord_for_rank(global_rank)
        if coord is None:
            return 0

        dp_idx = self._get_dim_index('dp')
        fsdp_idx = self._get_dim_index('fsdp')

        dp_rank = coord[dp_idx] if dp_idx is not None else None
        fsdp_rank = coord[fsdp_idx] if fsdp_idx is not None else None
        fsdp_world_size = self.fsdp_world_size if fsdp_idx is not None else 0

        data_rank = dp_rank
        if fsdp_world_size > 1:
            if dp_rank is not None and fsdp_rank is not None:
                data_rank = dp_rank * fsdp_world_size + fsdp_rank
            elif fsdp_rank is not None:
                data_rank = fsdp_rank

        if data_rank is None:
            data_rank = 0

        ulysses_size = self.ulysses_size or 1
        return data_rank // ulysses_size

    @property
    def data_world_size(self) -> int:
        """Consider all dp/fsdp ranks, uses to determine how to distribute the data"""
        dp_world_size = self.dp_world_size
        fsdp_world_size = self.fsdp_world_size
        ulysses_size = self.ulysses_size or 1
        if fsdp_world_size is not None and fsdp_world_size > 1:
            data_world_size = dp_world_size * fsdp_world_size if dp_world_size is not None else fsdp_world_size
        else:
            data_world_size = dp_world_size if dp_world_size is not None else 1

        assert data_world_size % ulysses_size == 0, (
            f'data_world_size: {data_world_size} cannot be divided by ulysses_size: {ulysses_size}.')
        return data_world_size // ulysses_size

    def _get_dp_fsdp_world_size(self) -> int:
        dp_world_size = self.dp_world_size or 1
        fsdp_world_size = self.fsdp_world_size or 1
        if dp_world_size <= 0:
            dp_world_size = 1
        if fsdp_world_size <= 0:
            fsdp_world_size = 1
        return dp_world_size * fsdp_world_size

    def get_slice(self, total_length: int, rank: Optional[int] = None) -> slice:
        world_size = self.data_world_size
        if world_size == 1:
            return slice(0, total_length)
        if rank is None:
            rank = self.data_rank
            if rank is None:
                rank = 0
                world_size = 1

        k, m = divmod(total_length, world_size)
        start = rank * k + min(rank, m)
        end = (rank + 1) * k + min(rank + 1, m)
        return slice(start, end)

    def get_tp_ranks(self) -> List[int]:
        """Get all ranks in the same TP group as the current rank."""
        rank = Platform.get_rank()
        if not self._has_dim('tp'):
            return [rank]

        tp_idx = self._get_dim_index('tp')
        coords = self._get_coord_for_rank(rank)

        if coords is None:
            return []

        slices = []
        for i, dim_val in enumerate(coords):
            if i == tp_idx:
                slices.append(slice(None))
            else:
                slices.append(dim_val)

        return sorted(self.mesh[tuple(slices)].flatten().tolist())

    def get_tp_last_ranks(self) -> List[int]:
        """Get a list of all ranks that are the last rank in their respective TP group."""
        if not self._has_dim('tp'):
            return self.mesh.flatten().tolist()

        tp_idx = self._get_dim_index('tp')
        tp_size = self.mesh.shape[tp_idx]

        slices = [slice(None)] * self.mesh.ndim
        slices[tp_idx] = tp_size - 1

        return sorted(self.mesh[tuple(slices)].flatten().tolist())

    def is_tp_last_rank(self, rank: Optional[int] = None) -> bool:
        """Check if the given rank is the last rank in its TP group."""
        if rank is None:
            rank = Platform.get_rank()

        if not self._has_dim('tp'):
            return True

        tp_idx = self._get_dim_index('tp')
        coords = self._get_coord_for_rank(rank)

        if coords is None:
            return False

        tp_size = self.mesh.shape[tp_idx]
        return coords[tp_idx] == tp_size - 1

    def is_pp_first_rank(self) -> bool:
        pp_ranks = self.get_pp_first_ranks()
        if pp_ranks is None:
            return False
        return Platform.get_rank() in pp_ranks

    def is_pp_last_rank(self) -> bool:
        pp_ranks = self.get_pp_last_ranks()
        if pp_ranks is None:
            return False
        return Platform.get_rank() in pp_ranks

    def get_pp_stage_ranks(self, stage: int) -> Optional[list[int]]:
        pp_dim_idx = self._get_dim_index('pp')

        if pp_dim_idx is None:
            if stage == 0:
                return self.mesh.flatten().tolist()
            raise None

        indices = [slice(None)] * len(self.mesh.shape)
        indices[pp_dim_idx] = stage

        return sorted(self.mesh[tuple(indices)].flatten().tolist())

    def get_pp_first_ranks(self) -> Optional[list[int]]:
        return self.get_pp_stage_ranks(0)

    def get_pp_last_ranks(self) -> Optional[list[int]]:
        pp_world_size = self.pp_world_size or 1
        return self.get_pp_stage_ranks(pp_world_size - 1)

    def get_collect_ranks(self) -> list[int]:
        """Get ranks for collecting slice_dp dispatch results.

        For slice_dp dispatch, data is split by data_rank (DP/FSDP dimensions).
        Within each data_rank group, outputs are identical (after all-gather for TP, etc.),
        so we only need one representative per data_rank.

        Returns: One rank per data_rank, preferring PP last stage.
        """
        cached = getattr(self, '_collect_ranks_cache', None)
        if cached is not None:
            return list(cached)
        data_ws = self.data_world_size
        collect_ranks = []

        # For each data_rank, find a representative global rank
        for data_rank in range(data_ws):
            # Find all global ranks that map to this data_rank
            candidates = [
                r for r in self.mesh.flatten().tolist() if self.get_data_rank_from_global_rank(r) == data_rank
            ]
            if not candidates:
                continue

            # Prefer PP last stage if PP exists
            pp_last = self.get_pp_last_ranks()
            if pp_last:
                pp_candidates = [r for r in candidates if r in pp_last]
                if pp_candidates:
                    candidates = pp_candidates

            # Take the smallest rank as representative
            collect_ranks.append(min(candidates))

        cached = sorted(collect_ranks)
        # The mesh is fixed at construction, so the representatives never change; caching spares
        # every slice_dp collect the O(world^2) rank->data_rank rescan of a large mesh.
        self._collect_ranks_cache = cached
        return list(cached)

    def has_dim(self, dim_name: str) -> bool:
        if self.mesh_dim_names is None:
            return False
        return dim_name in self.mesh_dim_names

    def get_dim_size(self, dim_name: str) -> int:
        if not self.has_dim(dim_name):
            raise ValueError(f"Dimension '{dim_name}' not found in mesh. Available: {self.mesh_dim_names}")

        dim_idx = self.mesh_dim_names.index(dim_name)
        return self.mesh.shape[dim_idx]


@dataclass
class DeviceGroup:
    """The device group to create/use resources

    name: The name of the device group, should be unique.
    ranks: The ranks of the device group, for example, 16, list(range(16))
    device_type: The device_type of the device group
    gpus_per_worker: The number of GPUs allocated for one process
    _device_mesh: Do not use, only for show logs.
    """

    name: str
    ranks: Union[List[int], int]
    device_type: str
    gpus_per_worker: int = 1
    visible_devices: Optional[Union[List[str], List[int], str, int]] = None
    shared: bool = False
    #: Node addresses paired with visible_devices for a view of an existing allocation.
    node_addresses: Optional[List[str]] = None
    _device_mesh: Dict[str, DeviceMesh] = field(default_factory=dict)


def data_parallel_width(mesh) -> int:
    """How many data-parallel shards a ``slice_dp`` dispatch splits a batch into (1 without a mesh).

    A batch handed to such a call must hold at least this many elements: an empty shard would
    leave its worker out of the collective. A caller that cannot guarantee it repeats the last
    element up to the width and trims the collected results.
    """
    for name in ('data_world_size', 'dp_world_size'):
        value = getattr(mesh, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return 1


def is_last_rank():
    import torch.distributed as dist
    if not dist.is_initialized():
        return True
    return dist.get_rank() == dist.get_world_size() - 1


def is_master():
    return Platform.is_master()
