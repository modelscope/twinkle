# Copyright (c) ModelScope Contributors. All rights reserved.
"""Run a Twinkle training step on two synthetic samples with a common prefix."""

import argparse
import json

import torch
from peft import LoraConfig

import twinkle
from twinkle import DeviceMesh
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-id', default='Qwen/Qwen3-0.6B')
    parser.add_argument('--device', choices=('cuda', 'npu'), default='cuda')
    parser.add_argument('--baseline', action='store_true', help='Use ordinary batched training.')
    args = parser.parse_args()

    if args.device == 'npu':
        import torch_npu  # noqa: F401

    mesh = DeviceMesh.from_sizes(world_size=1, dp_size=1, device_type=args.device)
    twinkle.initialize(mode='local', global_device_mesh=mesh)
    torch.manual_seed(42)
    model = TransformersModel(model_id=args.model_id,
                              device_mesh=mesh,
                              strategy='accelerate',
                              mixed_precision='no',
                              dtype=torch.float32,
                              attn_implementation='sdpa')
    model.add_adapter_to_model(
        'default',
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type='CAUSAL_LM',
                   target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']),
    )
    model.set_processor(InputProcessor, padding_free=False)
    model.set_optimizer('AdamW', lr=1e-5)
    model.set_lr_scheduler('ConstantLR', factor=1.0)

    prefix = [20 + i % 32 for i in range(96)]
    inputs = []
    for answer in ([52, 53, 54], [55, 56, 57]):
        inputs.append({
            'input_ids': prefix + answer,
            'attention_mask': [1] * (len(prefix) + len(answer)),
            'labels': [-100] * (len(prefix) - 1) + answer + [-100],
        })
    batch_rows = 2 if args.baseline else 1
    baseline_positions = sum(len(row['input_ids']) for row in inputs)
    observed_shape = None

    def verify_layout(module, positional, kwargs):
        nonlocal observed_shape
        observed_shape = tuple(kwargs['input_ids'].shape)
        positions = observed_shape[0] * observed_shape[1]
        fewer_positions = positions < baseline_positions
        if observed_shape[0] != batch_rows or fewer_positions == args.baseline:
            text_config = model.hf_config.get_text_config()
            gdn = next((layer for layer in module.modules()
                        if type(layer).__name__ == 'Qwen3_5GatedDeltaNet'), None)
            details = {
                'model_type': model.hf_config.model_type,
                'attention': text_config._attn_implementation,
                'world_size': mesh.world_size,
                'cp_tp_pp_sizes': [mesh.cp_world_size, mesh.tp_world_size, mesh.pp_world_size],
                'gdn_patch_enabled': model._gdn_padding_free_enabled,
                'gdn_kernel': getattr(getattr(gdn, 'chunk_gated_delta_rule', None), '__name__', None),
                'gdn_conv_kernel': getattr(getattr(gdn, 'causal_conv1d_fn', None), '__name__', None),
                'gdn_dtype': str(gdn.in_proj_qkv.weight.dtype) if gdn is not None else None,
                'input_keys': sorted(kwargs),
            }
            raise RuntimeError(f'Expected {batch_rows} model rows, got {observed_shape} for '
                               f'{baseline_positions} original positions. Prefix-sharing configuration: {details}')

    handle = model.model.register_forward_pre_hook(verify_layout, with_kwargs=True)
    try:
        outputs = model.forward_backward(inputs=inputs, micro_batch_size=2, share_prefix=not args.baseline)
    finally:
        handle.remove()
    if observed_shape is None:
        raise RuntimeError('The model forward did not expose its input layout.')
    model.clip_grad_and_step()
    print(json.dumps({
        'share_prefix': not args.baseline,
        'model_input_shape': observed_shape,
        'loss': float(outputs['loss']),
    }))


if __name__ == '__main__':
    main()
