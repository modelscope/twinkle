# Copyright (c) ModelScope Contributors. All rights reserved.
"""Temporary PEFT LoRA merge for dense weight publication.

PEFT merges adapters into the base parameters in place and unmerges them by subtracting the same
delta. In low precision the round trip can leave ULP-level residue on frozen base weights; that
is acceptable for BF16 publication and avoids holding an extra snapshot of the adapter targets.
"""

from contextlib import contextmanager
from peft import PeftModel
from typing import Iterable, List


@contextmanager
def merged_lora_adapters(models: Iterable):
    """Merge every PEFT adapter in ``models`` for the duration of the block, then unmerge."""
    peft_models: List[PeftModel] = [model for model in models if isinstance(model, PeftModel)]
    try:
        for model in peft_models:
            model.merge_adapter()
        yield
    finally:
        for model in peft_models:
            model.unmerge_adapter()
