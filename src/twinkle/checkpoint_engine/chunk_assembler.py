# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reassembly of a weight the sender split across several buckets (it splits any tensor larger than one bucket)."""
from __future__ import annotations

import torch
from typing import Any, Optional

from twinkle import get_logger

logger = get_logger()


class ChunkAssembler:
    """Collects the chunks of each split weight and hands it out once every byte has arrived."""

    def __init__(self, device, fallback_device=None) -> None:
        # The assembly buffer lives on ``device``; when that allocation fails it is retried on ``fallback_device``.
        self.device = device
        self.fallback_device = fallback_device
        self.parts: dict[str, dict[str, Any]] = {}

    def add(self, name: str, dtype, shape, nbytes: int, chunk_offset: int, total_nbytes: int, buf,
            offset: int) -> Optional[torch.Tensor]:
        """Copy the chunk ``buf[offset:offset + nbytes]`` into ``name``'s buffer; return the reassembled tensor
        once the last chunk has arrived, else ``None``."""
        part = self.parts.get(name)
        if part is None:
            device = self.device
            assembly = None
            if self.fallback_device is not None:
                try:
                    assembly = torch.empty(total_nbytes, dtype=torch.uint8, device=device)
                except torch.OutOfMemoryError:
                    logger.warning(f'the {total_nbytes}-byte assembly buffer for weight {name!r} does not fit in '
                                   f'free device memory; assembling it on {self.fallback_device} instead, which '
                                   'makes this sync slower.')
                    device = self.fallback_device
            if assembly is None:
                assembly = torch.empty(total_nbytes, dtype=torch.uint8, device=device)
            part = self.parts[name] = {
                'buffer': assembly,
                'dtype': dtype,
                'shape': shape,
                'total': total_nbytes,
                'received': 0,
            }
        elif part['total'] != total_nbytes or part['dtype'] != dtype or part['shape'] != shape:
            raise RuntimeError(f'Inconsistent chunk metadata for weight {name}: '
                               f'expected total={part["total"]}, dtype={part["dtype"]}, shape={part["shape"]}; '
                               f'got total={total_nbytes}, dtype={dtype}, shape={shape}.')
        if nbytes > 0:
            part['buffer'][chunk_offset:chunk_offset + nbytes].copy_(buf[offset:offset + nbytes])
        part['received'] += nbytes
        if part['received'] > part['total']:
            raise RuntimeError(f'Chunk overrun for weight {name}: received={part["received"]}, total={part["total"]}.')
        if part['received'] < part['total']:
            return None
        del self.parts[name]
        return part['buffer'].view(dtype=dtype).view(shape)

    def check_complete(self) -> None:
        """Raise when the stream ended while a weight is still missing chunks."""
        if self.parts:
            pending = ', '.join(sorted(self.parts)[:8])
            raise RuntimeError(
                f'Incomplete chunked weights at end of stream. Pending {len(self.parts)} weight(s): {pending}')
