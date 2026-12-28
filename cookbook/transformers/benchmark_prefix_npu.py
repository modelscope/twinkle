# Copyright (c) ModelScope Contributors. All rights reserved.
"""Run each mode in a fresh torchrun process. Fixed synthetic trajectories, no rollout."""
import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from peft import LoraConfig

import twinkle
from twinkle import DeviceMesh
from twinkle.model import TransformersModel


def local_tensor(x):
    if hasattr(x, 'to_local'):
        x = x.to_local()
    return x.detach().cpu().clone()


def metrics(actual, reference):
    # Accumulate in FP64 on the CPU. FP32 reductions on long LoRA vectors
    # can produce apparent cosine similarity greater than one.
    a, b = actual.detach().cpu().double().flatten(), reference.detach().cpu().double().flatten()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise RuntimeError('Invalid comparison tensors')
    aa, bb, ab = (torch.dot(x, y).item() for x, y in ((a, a), (b, b), (a, b)))
    delta = a - b
    dd = torch.dot(delta, delta).item()
    cosine = ab / math.sqrt(aa * bb) if aa and bb else None
    if cosine is not None and abs(cosine) > 1 + 1e-10:
        raise RuntimeError(f'Invalid cosine {cosine}')
    if cosine is not None:
        cosine = min(1., max(-1., cosine))
    return dict(dot=ab, relative_l2=math.sqrt(dd / bb) if bb else None, cosine=cosine,
                actual_norm=math.sqrt(aa), reference_norm=math.sqrt(bb), diff_norm=math.sqrt(dd),
                max_abs=delta.abs().max().item() if a.numel() else 0.)


def report(args, rank, **values):
    row = dict(task=args.task, mode=args.mode, rank=rank, **values)
    line = json.dumps(row, allow_nan=False)
    if values.get('event') not in ('gradient', 'hidden'):
        print(line, flush=True)
    if args.report_dir:
        path = Path(args.report_dir) / f'{args.task}-{args.mode}-{rank}.jsonl'
        with path.open('a') as out:
            print(line, file=out)


class FirstStep:
    """Compare the same logical response positions before the first optimizer update."""

    def __init__(self, model, args, rank, rows):
        self.args, self.rank = args, rank
        self.path = Path(args.compare_dir) / f'{args.task}-{rank}.pt'
        self.layers = {}
        self.trace = args.diagnose or args.trace_first
        self.handles = []
        self.rows = rows
        self.initial = {name: local_tensor(p) for name, p in model.model.named_parameters() if 'lora_' in name}
        if not self.initial:
            raise RuntimeError('No initial LoRA parameters found')
        self.base = None
        if args.mode == 'shared_only':
            self.path = self.path.with_suffix('.shared.pt')
        elif args.mode != 'plain':
            self.base = torch.load(self.path, map_location='cpu', weights_only=True)
            if self.base['rows'] != rows or self.base['model'] != args.model_id:
                raise RuntimeError('Plain reference has different inputs or checkpoint')
            reference = self.base['initial']
            if reference.keys() != self.initial.keys():
                raise RuntimeError('LoRA parameter names differ')
            for name, p in self.initial.items():
                if not torch.equal(reference[name], p):
                    raise RuntimeError(f'LoRA initialization differs from plain: {name}')
            report(args, rank, event='initial', identical_lora_tensors=len(reference))
        if self.trace:
            for name, layer in model.model.named_modules():
                if hasattr(layer, 'input_layernorm') and hasattr(layer, 'post_attention_layernorm'):
                    self.handles.append(layer.register_forward_hook(self.capture(name)))
            if not self.handles:
                raise RuntimeError('No decoder layers found for diagnostics')

    def capture(self, name):
        # Sampling must not save index_select indices for backward: checkpoint
        # recomputation skips the snapshot once the first forward has recorded it.
        @torch.no_grad()
        def hook(module, inputs, output):
            if name in self.layers:
                return
            x = output[0] if isinstance(output, tuple) else output
            self.layers[name] = local_tensor(x.detach().flatten(0, 1).index_select(0, self.indices))
        return hook

    def layout(self, ids, layout):
        p, r = self.args.prompt, self.args.response
        columns = [p - 1, p, p + r // 2, p + r - 1]
        if layout is None:
            indices = [i * (p + r) + col for i in range(len(self.rows)) for col in columns]
        else:
            if layout.branches != [r] * len(self.rows) or any(t != p for t in layout.trunks):
                raise RuntimeError('Unexpected synthetic prefix groups')
            indices = []
            for i, parent in enumerate(layout.parents.tolist()):
                indices.append((parent + 1) * p - 1)
                indices.extend(sum(layout.trunks) + i * r + col - p for col in columns[1:])
        self.indices = torch.tensor(indices, device=ids.device)

    def finish(self, model, result):
        for handle in self.handles:
            handle.remove()
        args, rank = self.args, self.rank
        grads = {name: local_tensor(p.grad) for name, p in model.model.named_parameters()
                 if 'lora_' in name and p.grad is not None}
        if not grads or (self.trace and len(self.layers) != len(self.handles)):
            raise RuntimeError('Incomplete first-step trace')
        logps = local_tensor(result['logps'])[:, args.prompt - 1:args.prompt - 1 + args.response].float()
        if logps.shape != (len(self.rows), args.response) or not torch.isfinite(logps).all():
            raise RuntimeError('Invalid supervised log probabilities')
        loss = float(result['loss'])
        flat = torch.cat([grads[key].flatten().float() for key in sorted(grads)])
        if not torch.isfinite(flat).all() or (not flat.norm().item() and int(os.environ.get('WORLD_SIZE', 1)) == 1):
            raise RuntimeError('Non-finite or zero LoRA gradient')
        if self.base is None:
            torch.save(dict(initial=self.initial, model=args.model_id, rows=self.rows, grads=grads,
                            layers=self.layers, logps=logps, loss=loss), self.path)
            report(args, rank, event='reference', loss=loss, mean_logp=float(logps.mean()),
                   grad_norm=flat.double().norm().item(), lora_grad_tensors=len(grads), decoder_layers=len(self.layers))
            return logps.tolist()

        base = self.base
        if base['grads'].keys() != grads.keys() or base['layers'].keys() != self.layers.keys():
            raise RuntimeError('Gradient or decoder layer names do not match plain run')

        def flatten(values):
            return torch.cat([values[key].flatten().float() for key in sorted(values)])

        delta = logps - base['logps']
        ratio = delta.clamp(-5, 5).exp()
        extra = {}
        if args.task == 'grpo':
            extra['ratio_outside_0_8_to_1_2'] = float(((ratio < .8) | (ratio > 1.2)).float().mean())
        report(args, rank, event='comparison', loss=loss, first_loss_delta=loss - base['loss'],
               logps=metrics(logps, base['logps']), mean_abs_logp_delta=float(delta.abs().mean()),
               **extra,
               local_grad=metrics(flat, flatten(base['grads'])))
        if self.trace:
            for name, value in self.layers.items():
                report(args, rank, event='hidden', layer=name, **metrics(value, base['layers'][name]))
            for name, value in grads.items():
                if value.numel() and (value.any() or base['grads'][name].any()):
                    report(args, rank, event='gradient', parameter=name, **metrics(value, base['grads'][name]))
        return base['logps'].tolist()


def synthetic_rows(args, rank):
    """Fixed deterministic inputs; perturb only suffixes for the optional diverse test."""
    size = args.batch_size
    group_size = args.rollouts if args.task == 'grpo' else size
    rng = random.Random(42 + rank)
    rows = []
    for i in range(size):
        group = i // group_size
        prompt = [20 + (j + group + rank) % 32 for j in range(args.prompt)]
        response = [60 + (i + j) % 32 for j in range(args.response)]
        if args.diverse:
            response[1:] = [rng.randrange(100, 4096) for _ in range(args.response - 1)]
        rows.append(dict(input_ids=prompt + response, position_ids=list(range(args.prompt + args.response)),
                         labels=[-100] * (args.prompt - 1) + response + [-100]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-dir', help='Compare first warmup step with the plain run')
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--mode', required=True, choices=['plain', 'padding_free', 'shared', 'shared_full', 'shared_only'])
    parser.add_argument('--task', choices=['sft', 'grpo'], default='sft')
    parser.add_argument('--prompt', type=int, default=256)
    parser.add_argument('--response', type=int, default=64)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--diagnose', action='store_true', help='One backward pass, no optimizer update')
    parser.add_argument('--report-dir')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--rollouts', type=int, default=2)
    parser.add_argument('--diverse', action='store_true')
    parser.add_argument('--trace-first', action='store_true', help='Sample decoder outputs on the first warmup only')
    args = parser.parse_args()
    if not 2 <= args.batch_size <= 32 or args.rollouts < 2 or args.rollouts % 2 or args.batch_size % args.rollouts:
        parser.error('choose 2..32 samples and an even rollout count dividing the batch size')
    if args.report_dir:
        Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    if (args.diagnose or args.task == 'grpo') and not args.compare_dir:
        parser.error('use --compare-dir and run plain first for this task')
    if args.diagnose and int(os.environ.get('WORLD_SIZE', 1)) != 1:
        parser.error('layer diagnostics require a single rank')
    if min(args.prompt, args.response, args.steps) <= 0 or args.warmup < 0:
        parser.error('positive lengths and steps required, warmup must be nonnegative')
    if args.compare_dir and not args.warmup:
        parser.error('gradient comparison requires a warmup step')
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    mesh = DeviceMesh.from_sizes(world_size=world, dp_size=1, fsdp_size=world, device_type='npu')
    twinkle.initialize(mode='local', global_device_mesh=mesh)
    torch.manual_seed(42)
    model = TransformersModel(model_id=args.model_id, device_mesh=mesh, mixed_precision='bf16',
                              dtype=torch.bfloat16, attn_implementation='flash_attention_2',
                              strategy='native_fsdp' if world > 1 else 'accelerate', kernels=['fla'])
    model.add_adapter_to_model('default', LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0., task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv']))
    model.set_processor('InputProcessor', padding_free=args.mode == 'padding_free', padding_side='right')
    model.set_optimizer('AdamW', lr=1e-5)
    model.set_lr_scheduler('ConstantLR', factor=1.)
    model.set_loss('GRPOLoss' if args.task == 'grpo' else 'CrossEntropyLoss')
    model._lazy_wrap_model()
    size = args.batch_size
    sharing = args.mode in ('shared', 'shared_full', 'shared_only')
    rows = synthetic_rows(args, rank)
    if world > 1:
        from torch.distributed.fsdp import FSDPModule
        if not dist.is_initialized() or dist.get_world_size() != world or not isinstance(model.model, FSDPModule):
            raise RuntimeError('Requested FSDP2 world was not initialized')
        adapters = [p for name, p in model.model.named_parameters() if 'lora_' in name and p.requires_grad]
        if not adapters or any(not any(x.is_shard() for x in getattr(p, 'placements', ())) for p in adapters):
            raise RuntimeError('Expected sharded FSDP2 LoRA parameters')
    from twinkle.kernel.ops.fla.npu import installed_fla_ops
    mixers = [m for m in model.model.modules() if hasattr(m, 'in_proj_qkv') and hasattr(m, 'conv1d')]
    patched = sum(installed_fla_ops(m) is not None for m in mixers)
    report(args, rank, event='setup', world_size=world, strategy=type(model.strategy).__name__,
           gdn_layers=len(mixers), gdn_fla_installed=patched,
           prompt=args.prompt, response=args.response, batch_size=size, rollouts=args.rollouts,
           diverse=args.diverse, model_id=args.model_id, mixed_precision=model.mixed_precision)
    if args.compare_dir:
        Path(args.compare_dir).mkdir(parents=True, exist_ok=True)
    probe = FirstStep(model, args, rank, rows) if args.compare_dir else None
    kwargs = {}
    if args.task == 'grpo':
        # With no old_logps, GRPOLoss uses the detached current policy on the first reference step.
        kwargs['advantages'] = [1., -1.] * (size // 2)
        if probe.base is not None:
            kwargs['old_logps'] = probe.base['logps'].tolist()
    if args.mode == 'shared_full':
        # Existing API disables supervised-only projection when callers request all logps.
        kwargs['output_fields'] = ('logps',)
    shapes = []

    def record(module, positional, inputs):
        ids = inputs.get('input_ids')
        if ids is None:
            ids = inputs['inputs_embeds']
        if probe is not None and probe.trace:
            probe.layout(ids, inputs.get('twinkle_shared_prefix_layout'))
        layout = inputs.get('twinkle_shared_prefix_layout')
        if sharing:
            groups = size // args.rollouts if args.task == 'grpo' else 1
            if layout is None or layout.trunks != [args.prompt] * groups or layout.branches != [args.response] * size:
                raise RuntimeError('Shared layout does not match the intended synthetic groups')
            expected = (1, groups * args.prompt + size * args.response)
            projection = inputs.get('logits_to_keep')
            if args.mode == 'shared_full' and projection is not None:
                raise RuntimeError('Expected full projection')
            expected_rows = groups + size * (args.response - 1)
            if args.mode != 'shared_full' and (projection is None or projection.numel() != expected_rows):
                raise RuntimeError('Supervised LM head projection did not match the branch layout')
        elif args.mode == 'padding_free':
            expected = (1, logical)
        else:
            expected = (size, args.prompt + args.response)
        if tuple(ids.shape[:2]) != expected:
            raise RuntimeError(f'Unexpected input shape {ids.shape}, expected {expected}')
        shapes.append((ids.size(0) * ids.size(1), inputs.get('twinkle_shared_prefix_layout') is not None))

    handle = model.model.register_forward_pre_hook(record, with_kwargs=True)
    times, losses = [], []
    logical = size * (args.prompt + args.response)
    for step in range(args.steps + args.warmup):
        if world > 1:
            dist.barrier()
        torch.npu.synchronize()
        if step == args.warmup:
            torch.npu.reset_peak_memory_stats()
            shapes.clear()
        start = time.perf_counter()
        result = model.forward_backward(inputs=[dict(row) for row in rows], micro_batch_size=size,
                                        share_prefix=sharing, **kwargs)
        if step == 0 and args.compare_dir:
            if not shapes or (sharing and not shapes[-1][1]):
                raise RuntimeError(f'Prefix layout missing: {shapes}')
            scores = probe.finish(model, result)
            if args.task == 'grpo':
                kwargs['old_logps'] = scores
            probe = None
            if args.diagnose:
                handle.remove()
                return
        model.clip_grad_and_step()
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        if step >= args.warmup:
            times.append(elapsed)
        losses.append(float(result['loss']))
        if not math.isfinite(losses[-1]):
            raise RuntimeError(f'Non-finite loss on step {step}')
    handle.remove()
    if len(shapes) != args.steps or (sharing and not all(hit for _, hit in shapes)):
        raise RuntimeError(f'Unexpected model layout: {shapes}')
    report(args, rank, event='benchmark', world_size=world, loss=losses, prompt=args.prompt, response=args.response,
           mean_step_s=statistics.mean(times), steps_s=times,
           peak_allocated_gib=torch.npu.max_memory_allocated() / 2**30,
           token_ratio=logical / statistics.mean(n for n, _ in shapes),
           micro_batch_hit_rate=statistics.mean(int(hit) for _, hit in shapes))


if __name__ == '__main__':
    main()
