# Copyright (c) ModelScope Contributors. All rights reserved.
"""Resumable single-node NPU checks. Only reports are exported, never the reference tensors."""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).with_name('benchmark_prefix_npu.py').resolve()
MODES = ('plain', 'padding_free', 'shared')
TESTS = ['tests/transformers/test_prefix_sharing_npu.py', 'tests/transformers/test_prefix_sharing.py']


def combined_gradient(parts):
    """Each rank owns disjoint FSDP2 shards. Combine dot products, never average cosines."""
    aa = math.fsum(g['actual_norm']**2 for g in parts)
    bb = math.fsum(g['reference_norm']**2 for g in parts)
    dd = math.fsum(g['diff_norm']**2 for g in parts)
    if min(aa, bb) <= 0:
        raise ValueError('Zero global gradient')
    cosine = math.fsum(g['dot'] for g in parts) / math.sqrt(aa * bb)
    if not math.isfinite(cosine) or abs(cosine) > 1 + 1e-10:
        raise ValueError('Invalid global gradient comparison')
    return math.sqrt(dd / bb), min(1., max(-1., cosine))


def read_result(folder, task, mode, world, steps):
    ranks = []
    for rank in range(world):
        path = folder / f'{task}-{mode}-{rank}.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if any((r['task'], r['mode'], r['rank']) != (task, mode, rank) for r in records):
            raise ValueError(f'Inconsistent rank report {path}')
        events = {r['event']: r for r in records}
        if events['setup']['world_size'] != world:
            raise ValueError('World size mismatch')
        for key in (['reference'] if mode in ('plain', 'shared_only') else ['initial', 'comparison']):
            if key not in events:
                raise ValueError(f'{path}: missing {key}')
        if steps and len(events['benchmark']['steps_s']) != steps:
            raise ValueError(f'{path}: incomplete timing')
        ranks.append(events)

    result = dict(task=task, mode=mode)
    if mode not in ('plain', 'shared_only'):
        comparisons = [r['comparison'] for r in ranks]
        relative, cosine = combined_gradient([c['local_grad'] for c in comparisons])
        result.update(grad_L2_pct=100 * relative, grad_cos=cosine,
                      max_abs_loss_delta=max(abs(c['first_loss_delta']) for c in comparisons),
                      logp_MAE=statistics.mean(c['mean_abs_logp_delta'] for c in comparisons),
                      max_logp_delta=max(c['logps']['max_abs'] for c in comparisons))
        if task == 'grpo':
            result['ratio_outside_pct'] = 100 * statistics.mean(c['ratio_outside_0_8_to_1_2'] for c in comparisons)
    if steps:
        batches = [r['benchmark'] for r in ranks]
        times = [max(step) for step in zip(*(b['steps_s'] for b in batches))]
        result.update(step_s=statistics.mean(times), std_s=statistics.pstdev(times),
                      peak_GiB=max(b['peak_allocated_gib'] for b in batches),
                      token_ratio=world / sum(1 / b['token_ratio'] for b in batches),
                      hit_pct=100 * statistics.mean(b['micro_batch_hit_rate'] for b in batches))
    return result


def summarize(folder, results, status):
    columns = ('step_s speedup vs_padding_free std_s peak_GiB memory_saved_pct token_ratio hit_pct '
               'max_abs_loss_delta grad_L2_pct grad_cos logp_MAE max_logp_delta ratio_outside_pct').split()
    lines = ['task mode ' + ' '.join(columns)]
    for row in results.values():
        if 'step_s' in row and row['mode'] != 'shared_only':
            base = results[row['task'] + '-plain']
            row['speedup'] = base['step_s'] / row['step_s']
            row['memory_saved_pct'] = 100 * (1 - row['peak_GiB'] / base['peak_GiB'])
            pf = results.get(row['task'] + '-padding_free')
            if pf:
                row['vs_padding_free'] = pf['step_s'] / row['step_s']
        values = ['-' if key not in row else f'{row[key]:.8g}' for key in columns]
        lines.append(' '.join([row['task'], row['mode'], *values]))
    lines.append('Status describes execution only. Check first-step errors separately.')
    lines.append(json.dumps(status))
    print(*lines, sep='\n', flush=True)
    (folder / 'summary.txt').write_text('\n'.join(lines) + '\n')
    (folder / 'summary.json').write_text(json.dumps(dict(status=status, results=results), indent=2))


def launch(cmd, log):
    with log.open('w') as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors='replace')
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                out.write(line)
            return proc.wait() == 0
        except BaseException:
            proc.terminate()
            proc.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--prompt', type=int, default=2048)
    parser.add_argument('--response', type=int, default=512)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--rollouts', type=int, default=2)
    parser.add_argument('--diverse', action='store_true')
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--shared-only', action='store_true',
                        help='Measure shared training independently. GRPO uses its own first-step scores.')
    parser.add_argument('--ablation', action='store_true', help='Also measure sharing without LM head pruning')
    parser.add_argument('--task', choices=['sft', 'grpo', 'both'], default='both')
    args = parser.parse_args()
    modes = MODES + ('shared_full',) if args.ablation else MODES
    if args.shared_only:
        if not args.model or args.ablation or args.diagnose:
            parser.error('--shared-only requires a model and a timing run without --ablation')
        modes = ('shared_only',)
    world = int(os.environ.get('NPROC_PER_NODE', '1'))
    if world < 1 or min(args.prompt, args.response, args.steps, args.warmup) < 1:
        parser.error('Positive lengths, world size, steps and warmup are required')
    if not 2 <= args.batch_size <= 32 or args.rollouts < 2 or args.rollouts % 2 or args.batch_size % args.rollouts:
        parser.error('Batch size must be 2..32 and divisible by an even rollout count')
    if args.diagnose and world > 1:
        parser.error('--diagnose traces a single NPU only')
    if args.model and not Path(args.model).is_dir() and Path(args.model).is_absolute():
        parser.error('Local model directory does not exist')
    work = args.resume.resolve() if args.resume else Path(tempfile.mkdtemp(prefix='prefix-results.', dir=ROOT))
    reports, cache = work / 'reports', work / 'local'
    print('Run directory:', work, flush=True)
    digest = hashlib.sha256()
    for p in [Path(__file__), DRIVER, *(ROOT / path for path in TESTS), *sorted((ROOT / 'src/twinkle').rglob('*.py'))]:
        digest.update(p.read_bytes())
    config = dict(vars(args), resume=None, world_size=world, sources=digest.hexdigest(), python=sys.executable)
    if args.resume:
        if not work.name.startswith('prefix-results.') or json.loads((work / 'config.json').read_text()) != config:
            parser.error('Settings or code changed. Resume with the original configuration or start a new run.')
    else:
        (work / 'config.json').write_text(json.dumps(config, indent=2))
    reports.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    (reports / 'config.json').write_text(json.dumps(config, indent=2))
    status, results = {}, {}
    try:
        check = """
import torch, torch_npu, transformers, twinkle, sys
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
from twinkle.kernel.ops.fla.npu import load_npu_fla_ops
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
print('Twinkle source:', twinkle.__file__)
for package in ('fla-core', 'flash-linear-attention', 'triton', 'triton-ascend', 'peft'):
    try:
        print(package, version(package))
    except PackageNotFoundError:
        print(package, 'no package metadata')
print('Torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'Transformers:', transformers.__version__,
      'NPU count:', torch.npu.device_count())
if not Path(twinkle.__file__).resolve().is_relative_to(Path('src').resolve()):
    raise RuntimeError('Wrong Twinkle import')
if not torch.npu.is_available() or torch.npu.device_count() < int(sys.argv[1]) or load_npu_fla_ops() is None:
    raise RuntimeError('Check visible NPU count and FLA installation')
print('NPU:', torch.npu.get_device_name(0))
"""
        if not launch([sys.executable, '-c', check, str(world)], reports / 'preflight.log'):
            status['preflight'] = 'failed'
            return 1
        if not args.diagnose:
            for test in TESTS:
                label = Path(test).stem
                flag = cache / (label + '.ok')
                if flag.exists():
                    status[label] = 'reused'
                    continue
                cmd = [sys.executable, '-m', 'pytest', '-v', '-s', '-ra', test]
                if not launch(cmd, reports / (label + '.log')):
                    status[label] = 'failed'
                    # The next suite and each benchmark run in separate processes.
                    continue
                flag.touch()
                status[label] = 'finished'
        if not args.model:
            return int('failed' in status.values())
        for task in (('sft', 'grpo') if args.task == 'both' else (args.task,)):
            suffix = '.shared.pt' if args.shared_only else '.pt'
            refs = [cache / f'{task}-{rank}{suffix}' for rank in range(world)]
            for mode in modes:
                name = f'{task}-{mode}'
                marker = cache / (name + '.ok')
                steps = 0 if args.diagnose else args.steps
                if marker.exists() and all(path.is_file() for path in refs):
                    try:
                        results[name] = read_result(reports, task, mode, world, steps)
                        status[name] = 'reused'
                        continue
                    except (OSError, KeyError, ValueError):
                        pass
                if mode == 'plain':
                    for target in modes:
                        (cache / f'{task}-{target}.ok').unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
                for rank in range(world):
                    (reports / f'{name}-{rank}.jsonl').unlink(missing_ok=True)
                cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(world),
                       str(DRIVER), '--model-id', args.model, '--task', task, '--mode', mode,
                       '--compare-dir', str(cache), '--report-dir', str(reports),
                       '--prompt', str(args.prompt), '--response', str(args.response),
                       '--batch-size', str(args.batch_size), '--rollouts', str(args.rollouts),
                       '--warmup', str(args.warmup), '--steps', str(args.steps)]
                if args.diagnose:
                    cmd.append('--diagnose')
                if world == 1:
                    cmd.append('--trace-first')
                if args.diverse:
                    cmd.append('--diverse')
                print('Running', name, flush=True)
                status[name] = 'incomplete'
                if launch(cmd, reports / (name + '.log')):
                    try:
                        results[name] = read_result(reports, task, mode, world, steps)
                        marker.touch()
                        status[name] = 'finished'
                        continue
                    except (OSError, KeyError, ValueError) as exc:
                        print(name, 'Invalid result:', exc, flush=True)
                status[name] = 'failed'
                if mode == 'plain':
                    break
        return int('failed' in status.values())
    finally:
        summarize(reports, results, status)
        archive = Path(str(work) + '.tar.gz')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(reports, arcname='reports')
        print('Report:', archive, flush=True)
        print('To resume, repeat the command with --resume', work.name, flush=True)


if __name__ == '__main__':
    sys.exit(main())
