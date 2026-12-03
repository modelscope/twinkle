# Copyright (c) ModelScope Contributors. All rights reserved.
"""Twinkle native-FSDP SFT entry; adapters can supply other audited recipes.

Data, update count, topology, and optimization parameters are explicit inputs.
This entry exports final full weights and no intermediate optimizer snapshots.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

from twinkle.harness.engine import atomic_json, digest, file_sha, read_json


def validate(spec):
    if spec.get('mode') != 'sft':
        raise ValueError('This entry executes SFT')
    for key in ('model', 'data', 'output'):
        if not Path(spec[key]).is_absolute():
            raise ValueError(key + ' must be absolute')
    for key in ('nodes', 'gpus_per_node', 'steps', 'batch_size', 'micro_batch_size', 'max_length'):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise ValueError(key + ' must be a positive integer')
    world = spec['nodes'] * spec['gpus_per_node']
    if spec['batch_size'] % world:
        raise ValueError('Global batch must be divisible by the training world size')
    if not math.isfinite(spec['learning_rate']) or spec['learning_rate'] <= 0:
        raise ValueError('A positive finite learning rate is required')
    if Path(spec['output']).exists():
        raise ValueError('Use a fresh output for each attempt')
    from .checkpoints import checkpoint_identity
    checkpoint_identity(spec['model'])


def checked_metrics(metrics):
    metrics = dict(metrics)
    metrics['loss'] = float(metrics['loss'])
    if 'grad_norm' in metrics:
        metrics['grad_norm'] = float(metrics['grad_norm'])
    if any(type(value) in (int, float) and not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError('Nonfinite training metric')
    return metrics


def train(spec):
    import ray

    import twinkle
    from twinkle import DeviceGroup, DeviceMesh
    from twinkle.infra._ray.ray_helper import RayHelper
    from twinkle.model import TransformersModel
    from twinkle.processor import InputProcessor
    from twinkle.template import Qwen3_5Template
    validate(spec)
    output = Path(spec['output'])
    output.mkdir(parents=True)
    world = spec['nodes'] * spec['gpus_per_node']
    os.environ['TWINKLE_RAY_NAMESPACE'] = 'posttrain-sft-' + digest(str(output.resolve()))[:16]
    # Each Ray training actor owns one visible device and uses LOCAL_RANK=0.
    os.environ['LOCAL_WORLD_SIZE'] = '1'
    try:
        twinkle.initialize(
            mode='ray',
            nproc_per_node=spec['gpus_per_node'],
            lazy_collect=False,
            groups=[DeviceGroup(name='posttrain', ranks=list(range(world)), device_type='GPU')])
        mesh = DeviceMesh.from_sizes(world_size=world, fsdp_size=world, dp_size=1)
        template = Qwen3_5Template(
            spec['model'],
            max_length=spec['max_length'],
            enable_thinking=spec.get('enable_thinking', True),
            truncation_strategy='delete')
        rows = [json.loads(line) for line in Path(spec['data']).read_text().splitlines() if line.strip()]
        encoded = template.batch_encode(rows, add_generation_prompt=False)
        if isinstance(encoded, dict):
            encoded = [dict(zip(encoded, values)) for values in zip(*encoded.values())]
        encoded = [r for r in encoded if r.get('input_ids') is not None and len(r['input_ids']) > 0]
        if len(encoded) < spec['batch_size'] or any(not any(x != -100 for x in r['labels']) for r in encoded):
            raise ValueError('Need a complete batch of supervised samples')
        model = TransformersModel(
            model_id=spec['model'],
            device_mesh=mesh,
            remote_group='posttrain',
            strategy='native_fsdp',
            memory_efficient_init=True,
            mixed_precision='bf16',
            torch_dtype='float32',
            fsdp_config={
                'reshard_after_forward': True,
                **spec.get('fsdp_config', {})
            })
        model.set_processor(InputProcessor, padding_free=spec.get('padding_free', False))
        model.set_template(
            'Qwen3_5Template',
            model_id=spec['model'],
            max_length=spec['max_length'],
            enable_thinking=spec.get('enable_thinking', True),
            truncation_strategy='raise')
        model.set_optimizer('AdamW', lr=spec['learning_rate'], weight_decay=spec.get('weight_decay', .01))
        model.set_lr_scheduler('CosineAnnealingLR', T_max=spec['steps'], eta_min=0)
        model.set_loss('CrossEntropyLoss')
        for step in range(1, spec['steps'] + 1):
            start = time.monotonic()
            offset = (step - 1) * spec['batch_size']
            batch = [encoded[(offset + i) % len(encoded)] for i in range(spec['batch_size'])]
            model.forward_backward(inputs=batch, micro_batch_size=spec['micro_batch_size'])
            model.clip_grad_and_step(max_grad_norm=spec.get('max_grad_norm', 1.))
            metrics = checked_metrics(model.calculate_metric(is_training=True))
            seconds = time.monotonic() - start
            metrics.update(
                optimizer_updates=step,
                seconds=seconds,
                input_tokens_per_second=sum(len(r['input_ids']) for r in batch) / seconds,
                supervised_tokens_per_second=sum(sum(int(x != -100) for x in r['labels']) for r in batch) / seconds)
            atomic_json(output / 'progress.json', metrics)
            with (output / 'metrics.jsonl').open('a') as log:
                log.write(json.dumps(metrics) + '\n')
        model.save(
            name='final',
            output_dir=str(output),
            save_optimizer=False,
            consumed_train_samples=spec['steps'] * spec['batch_size'])
        from .checkpoints import checkpoint_identity
        checkpoint, _ = checkpoint_identity(output / 'final')
        atomic_json(
            output / 'result.json', {
                'status': 'succeeded',
                'mode': 'sft',
                'parent_model': spec['model'],
                'checkpoint': checkpoint,
                'optimizer_updates': spec['steps'],
                'data_sha256': file_sha(spec['data'])
            })
    finally:
        RayHelper.teardown()
        ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    train(read_json(parser.parse_args().spec))
