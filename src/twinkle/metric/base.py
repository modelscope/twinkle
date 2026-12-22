# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, Dict, List, Tuple, Union

from twinkle import Platform, torch_util
from twinkle.data_format import InputFeature, ModelOutput
from twinkle.utils import get_logger

logger = get_logger()


def format_grad_norm(grad_norm: float) -> str:
    """Six fixed decimals; a nonzero norm below 1e-6 in magnitude would print as 0.000000, so it is
    shown in scientific notation instead."""
    return f'{grad_norm:.6f}' if grad_norm == 0 or abs(grad_norm) >= 1e-6 else f'{grad_norm:.3e}'


class Metric:

    _scalar_gather = False
    _scalar_gather_schema: Tuple[Tuple[str, str], ...] = ()
    _scalar_gather_optional_keys: Tuple[str, ...] = ()

    def __init__(self, device_mesh, process_group, **kwargs):
        self.process_group = process_group
        self.device_mesh = device_mesh

    def accumulate(self, inputs: Union[InputFeature, List[InputFeature]], outputs: ModelOutput, **kwargs):
        ...

    def calculate(self):
        ...

    def reset(self):
        ...

    @staticmethod
    def _encode_scalar_field(value: Any, kind: str) -> tuple[float, int, bool]:
        if value is None:
            return 0.0, 0, True
        if kind == 'bool':
            if not isinstance(value, bool):
                return 0.0, 0, False
            return float(value), 1, True
        if kind == 'int':
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return 0.0, 0, False
            try:
                numeric = float(value)
            except (OverflowError, ValueError):
                return 0.0, 0, False
            if not numeric.is_integer() or abs(numeric) > (1 << 53):
                return 0.0, 0, False
            return numeric, 1, True
        if kind == 'float':
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return 0.0, 0, False
            return float(value), 1, True
        return 0.0, 0, False

    def _gather_scalar_rows(self, local_results: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
        """Gather fixed-schema scalar metric rows with tensor collectives instead of object pickling."""
        import torch
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return local_results
        schema = self._scalar_gather_schema
        if not schema:
            return None
        optional_keys = self._scalar_gather_optional_keys
        row = local_results[0] if len(local_results) == 1 and isinstance(local_results[0], dict) else None
        valid = row is not None
        values = []
        if row is not None:
            known = {key for key, _ in schema} | set(optional_keys)
            if set(row) - known:
                valid = False
        for key, kind in schema:
            if row is None or key not in row:
                value, present, ok = 0.0, 0, True
                if row is not None:
                    valid = False
            else:
                value, present, ok = self._encode_scalar_field(row[key], kind)
            if not ok:
                valid = False
            values.extend((value, float(present)))
        optional_flags = []
        for key in optional_keys:
            optional_value = None if row is None else row.get(key)
            if optional_value not in (None, {}, [], ()):
                optional_flags.append(1.0)
            else:
                if optional_value is not None and not isinstance(optional_value, dict):
                    valid = False
                optional_flags.append(0.0)
        values.extend(optional_flags)
        values.append(1.0 if valid else 0.0)
        world_size = dist.get_world_size(group=self.process_group)
        if world_size <= 1:
            return local_results
        try:
            backend = str(dist.get_backend(self.process_group)).lower()
        except (RuntimeError, ValueError, TypeError):
            backend = ''
        device = torch.device('cpu') if backend in ('', 'gloo') else Platform.get_local_device()
        local = torch.tensor(values, dtype=torch.float64, device=device)
        gathered = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local, group=self.process_group)
        rows = []
        for tensor in gathered:
            data = tensor.tolist()
            if data[-1] < 0.5:
                logger.warning_once('%s scalar gather schema mismatch; falling back to gather_object',
                                    type(self).__name__)
                return None
            optional = data[len(schema) * 2:len(schema) * 2 + len(optional_keys)]
            if any(flag > 0.5 for flag in optional):
                logger.warning_once('%s scalar gather has optional keys; falling back to gather_object',
                                    type(self).__name__)
                return None
            reconstructed = {}
            offset = 0
            for key, kind in schema:
                value, present = data[offset], data[offset + 1] > 0.5
                offset += 2
                if not present:
                    reconstructed[key] = None
                elif kind == 'int':
                    reconstructed[key] = int(value)
                elif kind == 'bool':
                    reconstructed[key] = bool(value > 0.5)
                else:
                    reconstructed[key] = float(value)
            for key in optional_keys:
                reconstructed[key] = {}
            rows.append(reconstructed)
        return rows

    def gather_results(self, local_results: List[Dict[str, Any]]):
        if self.device_mesh is not None and self.process_group is not None:
            if self._scalar_gather:
                rows = self._gather_scalar_rows(local_results)
                if rows is not None:
                    return rows
            all_results = torch_util.gather_object(local_results, self.device_mesh, self.process_group)
        else:
            all_results = local_results
        return all_results
