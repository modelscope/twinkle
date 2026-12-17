# Copyright (c) ModelScope Contributors. All rights reserved.
from types import MethodType
from typing import TYPE_CHECKING, Any

from twinkle.patch import Patch

if TYPE_CHECKING:
    import torch

_MARKER = '_twinkle_sp_deepstack_patched'


class Qwen3VLDeepstackSPPatch(Patch):
    """Make Qwen3-VL's ``_deepstack_process`` sequence-parallel aware.

    Applied per model instance via ``apply_patch(model, ..., sequence_parallel=sp)``; idempotent.
    Splits the visual masks/embeds to the local sequence shard, and on pure-text shards keeps the
    vision path in the autograd graph so cross-rank gradient sync does not hang.
    """

    def __call__(self, module: 'torch.nn.Module', *args, **kwargs) -> Any:
        sequence_parallel = kwargs.get('sequence_parallel', None)
        if module is None or sequence_parallel is None:
            return module

        def _patch_one(submodule: 'torch.nn.Module') -> bool:
            origin = getattr(submodule, '_deepstack_process', None)
            if not callable(origin):
                return False
            if getattr(submodule, _MARKER, False):
                return False

            def _deepstack_process(_self, hidden_states, visual_pos_masks, visual_embeds):
                world_size = sequence_parallel.world_size
                if world_size and world_size > 1 and visual_pos_masks is not None:
                    visual_pos_masks, visual_embeds = sequence_parallel.pad_and_split_mm_tokens(
                        visual_pos_masks, visual_embeds)
                if visual_pos_masks is None:
                    # Pure-text shard: keep the vision path in the autograd graph without altering
                    # values, so cross-rank gradient sync does not hang.
                    return hidden_states + visual_embeds.mean() * 0
                visual_pos_masks = visual_pos_masks.to(hidden_states.device)
                visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
                if hidden_states.ndim == 3 and visual_pos_masks.ndim == 3:
                    # Squeeze the trailing mask dim for qwen3-omni on transformers<5.0.
                    visual_pos_masks = visual_pos_masks[..., 0]
                # Clone the whole tensor, not just the masked slice (huggingface/transformers#41535):
                # the scatter writes in place and hidden_states may be an autograd view under checkpointing/SP.
                hidden_states = hidden_states.clone()
                local_this = hidden_states[visual_pos_masks, :] + visual_embeds
                hidden_states[visual_pos_masks, :] = local_this
                return hidden_states

            submodule._deepstack_process = MethodType(_deepstack_process, submodule)
            setattr(submodule, _MARKER, True)
            return True

        # ``nn.Module.modules()`` yields ``module`` itself first, so iterating covers the whole
        # tree including the root; the marker keeps it idempotent.
        for submodule in module.modules():
            _patch_one(submodule)
        return module
