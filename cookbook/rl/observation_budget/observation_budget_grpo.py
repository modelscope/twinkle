#!/usr/bin/env python3
# Copyright (c) ModelScope Contributors. All rights reserved.
"""GRPO training & Gate-0 evaluation for ObservationBudgetPolicy on long-horizon tasks.

Usage on Ascend A3 (two NPUs, policy on rank 0 and vLLM sampler on rank 1 for training;
sampler-only single-NPU for ``--mode rollout_gate0``):

    python observation_budget_grpo.py --mode rollout_gate0 --family shard_audit --output-dir /path/g0_shard
    python observation_budget_grpo.py --mode train --arm fold --family shard_audit --seed 42 --output-dir /path/fold42
"""
from __future__ import annotations

import argparse
import os
import sys
import json
import random
import time
from pathlib import Path
from typing import Any

from peft import LoraConfig

import twinkle
from twinkle import DeviceGroup, DeviceMesh
from twinkle.advantage import GRPOAdvantage
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.sampler import vLLMSampler
from twinkle.template import Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.rollout import MultiTurnRollout, ObservationBudgetPolicy

from long_horizon_tasks import FAMILIES, build_batch, make_batch_id, make_env, score_trajectory, task_prompt


class HeadTailAblationPolicy(ObservationBudgetPolicy):
    """Experiment-only ablation arm: same slot budget, dumb head-tail text cut (no src change)."""

    def prepare_observations(self, observations, *, tokenizer, current_tokens, max_tokens=None,
                             turns_completed=0, max_turns=6, turn_budget=1024, context_hint=''):
        n = len(observations)
        if n == 0:
            return []
        limit = max_tokens if max_tokens is not None else 16384
        rem_turns = max(0, max_turns - turns_completed - 1)
        reserve = rem_turns * max(32, turn_budget // 2) + turn_budget + 256 + 48 * n
        total = max(0, limit - current_tokens - reserve)
        per_slot = max(16, min(self.max_obs_tokens, total // n))
        out = []
        for text in observations:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) <= per_slot:
                out.append(text)
            else:
                lo, hi, best = 0, len(text), ''
                while lo <= hi:
                    mid = (lo + hi) // 2
                    keep_head = max(1, mid // 2)
                    keep_tail = max(1, mid - keep_head)
                    cand = text[:keep_head] + ' [...] ' + (text[-keep_tail:] if keep_tail < len(text) else '')
                    if len(tokenizer.encode(cand, add_special_tokens=False)) <= per_slot:
                        best = cand
                        lo = mid + 1
                    else:
                        hi = mid - 1
                out.append(best if best else '')
        return out


def make_policy(kind: str, args) -> ObservationBudgetPolicy | None:
    if kind == 'std':
        return None
    if kind == 'head_tail':
        return HeadTailAblationPolicy(max_obs_tokens=args.max_obs_tokens)
    return ObservationBudgetPolicy(max_obs_tokens=args.max_obs_tokens)


def build_rollouts(sampler, template_name, model_id, context_budget, max_turns, turn_max_tokens, family, policy):
    template = Template(
        model_id, max_length=context_budget, truncation_strategy='delete', enable_thinking=False)
    env = make_env(family, root=str(Path('/tmp/obs_budget_env')))
    common = dict(
        sampler=sampler, template=template, env=env, max_turns=max_turns,
        max_trajectory_tokens=context_budget, observation_policy=policy)
    train = MultiTurnRollout(
        **common,
        sampling_params=SamplingParams(
            max_tokens=turn_max_tokens, num_samples=1, logprobs=1, temperature=1.2, top_p=1.0, seed=None),
        seed=20261224)
    eval_rollout = MultiTurnRollout(
        **common,
        sampling_params=SamplingParams(
            max_tokens=turn_max_tokens, num_samples=1, logprobs=1, temperature=0.0, top_p=1.0),
        seed=424242)
    # Set episode parallelism on the instance attribute to avoid colliding with the
    # remote_class dispatcher keyword (current main reserves concurrency/max_concurrency).
    train.concurrency = 16
    eval_rollout.concurrency = 16
    return train, eval_rollout, env


def rollout_prompts(rollout, family, ids, num_samples, seed_tag, split='train'):
    ep_meta = {}
    expanded = []
    for gi, idx in enumerate(ids):
        bid = make_batch_id(family, idx, split)
        text = task_prompt({'batch_id': bid, **build_batch(bid, family)})
        for s in range(num_samples):
            ep_id = f'{seed_tag}_{gi}_{s}'
            ep_meta[ep_id] = (idx, bid)
            expanded.append({
                'messages': [{'role': 'user', 'content': text}],
                'episode_id': ep_id,
                'group_key': str(gi),
                'sample_index': s,
            })
    t0 = time.perf_counter()
    rows = rollout(expanded)
    dt = time.perf_counter() - t0
    by_idx = {idx: [] for idx in ids}
    for r in rows:
        meta = ep_meta.get(r.get('episode_id'))
        if meta is not None:
            by_idx[meta[0]].append((meta[1], r))
        else:
            by_idx[ids[0]].append(('unknown', r))
    return by_idx, dt


def summarize_episodes(by_idx, family, num_samples):
    all_pass, all_partial, trunc, errors, turns_list, sup_tokens = [], [], [], [], [], []
    nondeg = 0
    valid_groups = 0
    group_rewards = []
    for idx, group in by_idx.items():
        group = group[:num_samples]
        rewards = []
        for bid, r in group:
            sc = score_trajectory(family, bid, r.get('messages') or [])
            all_pass.append(1.0 if sc['pass'] else 0.0)
            all_partial.append(sc['partial_reward'])
            trunc.append(1.0 if r.get('truncated') else 0.0)
            errors.append(1.0 if r.get('error') else 0.0)
            turns_list.append(float(r.get('turns') or 0))
            sup_tokens.append(len(r.get('response_token_ids') or []))
            rewards.append(sc['partial_reward'])
        group_rewards.append([round(x, 4) for x in rewards])
        if len(rewards) == num_samples:
            valid_groups += 1
            if max(rewards) > min(rewards) + 1e-6:
                nondeg += 1
    n = max(1, len(all_pass))
    reasons = [str(r.get('stop_reason')) for g in by_idx.values() for _, r in g[:num_samples]]
    return {
        'pass_at_1': sum(all_pass) / n,
        'mean_partial_reward': sum(all_partial) / n,
        'truncation_rate': sum(trunc) / max(1, len(trunc)),
        'error_rate': sum(errors) / max(1, len(errors)),
        'mean_turns': sum(turns_list) / max(1, len(turns_list)),
        'mean_supervised_tokens': sum(sup_tokens) / max(1, len(sup_tokens)),
        'nondegenerate_group_rate': nondeg / max(1, valid_groups),
        'n_episodes': len(all_pass),
        'valid_groups': valid_groups,
        'group_rewards': group_rewards,
        'stop_reasons': {k: reasons.count(k) for k in sorted(set(reasons))},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('rollout_gate0', 'train'), default='train')
    p.add_argument('--arm', choices=('std', 'fold', 'head_tail'), default='fold')
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model-id', default='/workspace/models/Qwen3-4B-Instruct-2507')
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--prompts-per-step', type=int, default=4)
    p.add_argument('--num-generations', type=int, default=4)
    p.add_argument('--micro-batch-size', type=int, default=1)
    p.add_argument('--max-turns', type=int, default=6)
    p.add_argument('--turn-max-tokens', type=int, default=1536)
    p.add_argument('--context-budget', type=int, default=16384)
    p.add_argument('--max-obs-tokens', type=int, default=1400)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--eval-size', type=int, default=32)
    p.add_argument('--eval-steps', type=int, default=5)
    p.add_argument('--gate0-tasks', type=int, default=10)
    p.add_argument('--gate0-arms', default='std,fold')
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'rollout_gate0':
        # Single-NPU frozen-base rollout gate (no training model loaded).
        sampler_mesh = DeviceMesh.from_sizes(world_size=1, dp_size=1)
        groups = [DeviceGroup(name='sampler', ranks=[0], device_type='NPU')]
        twinkle.initialize(mode='ray', nproc_per_node=1, groups=groups, lazy_collect=False)
        sampler = vLLMSampler(
            model_id=args.model_id,
            engine_args={
                'gpu_memory_utilization': 0.7, 'max_model_len': args.context_budget,
                'enable_lora': False, 'enforce_eager': True, 'enable_prefix_caching': True,
            },
            device_mesh=sampler_mesh, remote_group='sampler')
        template_name = get_template_for_model(args.model_id)
        sampler.set_template(template_name, model_id=args.model_id, enable_thinking=False)
        results = {}
        for arm in args.gate0_arms.split(','):
            pol = make_policy(arm, args)
            tr, ev, env = build_rollouts(
                sampler, template_name, args.model_id, args.context_budget,
                args.max_turns, args.turn_max_tokens, args.family, pol)
            ids = list(range(1000, 1000 + args.gate0_tasks))
            # Use disjoint probe task indices so gate0 never touches training/eval held-out sets.
            by_idx, dt = rollout_prompts(ev, args.family, ids, 4, f'g0_{arm}', split='eval')
            summary = summarize_episodes(by_idx, args.family, 4)
            summary['wall_time_s'] = dt
            summary['arm'] = arm
            results[arm] = summary
            print('GATE0_ARM', args.family, json.dumps(summary), flush=True)
        (out_dir / 'gate0_summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        twinkle.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    # Full GRPO training arm: policy on NPU rank 0, vLLM sampler on NPU rank 1.
    random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)

    policy_mesh = DeviceMesh.from_sizes(world_size=1, fsdp_size=1, dp_size=1)
    sampler_mesh = DeviceMesh.from_sizes(world_size=1, dp_size=1)
    groups = [
        DeviceGroup(name='policy', ranks=[0], device_type='NPU'),
        DeviceGroup(name='sampler', ranks=[1], device_type='NPU'),
    ]
    twinkle.initialize(mode='ray', nproc_per_node=2, groups=groups, lazy_collect=False)

    template_name = get_template_for_model(args.model_id)
    policy = TransformersModel(
        model_id=args.model_id, device_mesh=policy_mesh, remote_group='policy',
        mixed_precision='bf16', attn_implementation='sdpa', gradient_checkpointing=True)
    policy.add_adapter_to_model(
        'default',
        LoraConfig(target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], r=16, lora_alpha=32, lora_dropout=0.0),
        gradient_accumulation_steps=1)
    policy.set_optimizer('AdamW', lr=args.learning_rate)
    policy.set_loss('GRPOLoss', epsilon=0.2)
    policy.set_processor(InputProcessor, padding_free=False, padding_side='right')
    policy.set_template(template_name, model_id=args.model_id, enable_thinking=False, max_length=args.context_budget)

    sampler = vLLMSampler(
        model_id=args.model_id,
        engine_args={
            'gpu_memory_utilization': 0.55, 'max_model_len': args.context_budget,
            'max_lora_rank': 16, 'enable_lora': True, 'enforce_eager': True, 'enable_prefix_caching': True,
        },
        device_mesh=sampler_mesh, remote_group='sampler')
    sampler.set_template(template_name, model_id=args.model_id, enable_thinking=False)
    ckpt = CheckpointEngineManager(model=policy, sampler=sampler)
    ckpt.sync_weights(merge_and_sync=False)
    ckpt.sync_weights(merge_and_sync=False)
    sampler.reset_prefix_cache()

    pol_obj = make_policy(args.arm, args)
    rollout_train, rollout_eval, env = build_rollouts(
        sampler, template_name, args.model_id, args.context_budget,
        args.max_turns, args.turn_max_tokens, args.family, pol_obj)

    def sync():
        ckpt.sync_weights(merge_and_sync=False)
        sampler.reset_prefix_cache()

    def run_eval(step):
        print(f'EVAL_BEGIN step={step} {time.strftime("%H:%M:%S")}', flush=True)
        ids = [500000 + i for i in range(args.eval_size)]
        by_idx, dt = rollout_prompts(rollout_eval, args.family, ids, 1, f'ev_s{step}', split='eval')
        passes, partials, corrects, turns_ev, trunc_ev = [], [], [], [], []
        empties = 0
        debug_rows = []
        for idx, group in by_idx.items():
            rows = [pair[1] for pair in group[:1]]
            bid = make_batch_id(args.family, idx, 'eval')
            if not rows:
                empties += 1
                passes.append(0.0)
                partials.append(0.0)
                corrects.append(0.0)
                continue
            sc = score_trajectory(args.family, bid, rows[0].get('messages') or [])
            passes.append(1.0 if sc['pass'] else 0.0)
            partials.append(sc['partial_reward'])
            corrects.append(float(sc['correct_items']))
            turns_ev.append(float(rows[0].get('turns') or 0))
            trunc_ev.append(1.0 if rows[0].get('truncated') else 0.0)
            if len(debug_rows) < 4:
                dbg = {'idx': idx, 'bid_expected': bid, 'sc': sc, 'turns': rows[0].get('turns'),
                       'truncated': rows[0].get('truncated'), 'assistant_turns': []}
                for m in (rows[0].get('messages') or []):
                    if m.get('role') == 'assistant':
                        tcs = m.get('tool_calls') or []
                        dbg['assistant_turns'].append({
                            'content_head': str(m.get('content'))[:200],
                            'names': [(t.get('function') or {}).get('name') for t in tcs],
                            'args_head': str([(t.get('function') or {}).get('arguments') for t in tcs])[:600],
                        })
                debug_rows.append(dbg)
        (out_dir / f'eval_debug_step{step}.json').write_text(
            json.dumps(debug_rows, ensure_ascii=False, indent=2), encoding='utf-8')
        rec = {
            'step': step, 'eval_pass_at_1': sum(passes) / max(1, len(passes)),
            'eval_partial_reward': sum(partials) / max(1, len(partials)),
            'eval_hop_acc': sum(partials) / max(1, len(partials)),
            'eval_mean_correct': sum(corrects) / max(1, len(corrects)),
            'eval_empty_groups': empties,
            'eval_mean_turns': sum(turns_ev) / max(1, len(turns_ev)),
            'eval_trunc_rate': sum(trunc_ev) / max(1, len(trunc_ev)),
            'eval_time_s': dt,
        }
        with (out_dir / 'eval.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print('FIXED_EVAL', args.arm, args.family, args.seed, json.dumps(rec), flush=True)
        return rec

    metrics_path = out_dir / 'metrics.jsonl'
    metrics_path.write_text('', encoding='utf-8')
    (out_dir / 'eval.jsonl').write_text('', encoding='utf-8')
    grpo = GRPOAdvantage(num_generations=args.num_generations, scale_rewards='group')
    t_start = time.monotonic()
    sync()
    run_eval(0)

    train_pool = list(range(0, 512))  # train batch ids TR-00000..TR-00511 (disjoint from eval 500000+)
    rng = random.Random(args.seed)
    order = list(train_pool)
    rng.shuffle(order)
    cursor = 0

    for step in range(1, args.steps + 1):
        t_step0 = time.perf_counter()
        t_roll0 = time.perf_counter()
        # Single-wave oversampling: sample P+2 candidate groups in one rollout, then pick the
        # first P groups with all num_generations members valid (no serial retry waves).
        n_cand = args.prompts_per_step + 2
        cand, cand_set = [], set()
        while len(cand) < n_cand:
            if cursor >= len(order):
                order = list(train_pool)
                rng.shuffle(order)
                cursor = 0
            nxt = order[cursor]
            cursor += 1
            if nxt not in cand_set:
                cand.append(nxt)
                cand_set.add(nxt)
        by_idx, _ = rollout_prompts(
            rollout_train, args.family, cand, args.num_generations, f'train_s{step}', split='train')
        groups_kept = []
        for idx in cand:
            grp = [row for _bid, row in by_idx.get(idx, [])[:args.num_generations]
                   if not row.get('error') and row.get('response_token_ids')]
            if len(grp) == args.num_generations:
                groups_kept.append((idx, grp))
            if len(groups_kept) >= args.prompts_per_step:
                groups_kept = groups_kept[:args.prompts_per_step]
                break
        t_roll = time.perf_counter() - t_roll0

        if not groups_kept:
            raise RuntimeError(f'step {step}: no complete groups returned in rollout')
        flat_rows, rewards = [], []
        for gidx, (task_idx, grp) in enumerate(groups_kept):
            bid = make_batch_id(args.family, task_idx, 'train')
            for r in grp:
                r['group_key'] = f'g{step}_{gidx}'
                sc = score_trajectory(args.family, bid, r.get('messages') or [])
                rewards.append(sc['partial_reward'])
                flat_rows.append(r)

        print(f'TRAIN_ROLLOUT_DONE step={step} {time.strftime("%H:%M:%S")} groups={len(groups_kept)}', flush=True)
        scores = [{'rewards': {'orm': {'accuracy': r}}} for r in rewards]
        t_train0 = time.perf_counter()
        updated, adv_summary = grpo(flat_rows, scores=scores, global_step=step)
        fb_out = policy.forward_backward(
            inputs=updated, micro_batch_size=args.micro_batch_size, temperature=1.0)
        policy.clip_grad_and_step()
        t_train = time.perf_counter() - t_train0
        loss_val = float(fb_out['loss']) if isinstance(fb_out, dict) and fb_out.get('loss') is not None else None

        grp_rewards = [rewards[i:i + args.num_generations] for i in range(0, len(rewards), args.num_generations)]
        nondeg = sum(1 for g in grp_rewards if max(g) > min(g)) / max(1, len(grp_rewards))
        train_passes = []
        k = 0
        for task_idx, grp in groups_kept:
            bid = make_batch_id(args.family, task_idx, 'train')
            for r in grp:
                sc = score_trajectory(args.family, bid, r.get('messages') or [])
                train_passes.append(1.0 if sc['pass'] else 0.0)
                k += 1
        rec = {
            'step': step, 'arm': args.arm, 'family': args.family, 'seed': args.seed,
            'train_pass_rate': sum(train_passes) / max(1, len(train_passes)),
            'train_partial_reward': sum(rewards) / max(1, len(rewards)),
            'train_hop_acc': sum(rewards) / max(1, len(rewards)),
            'nondegenerate_group_rate': nondeg,
            'rollout_truncated_rate': sum(1.0 for r in flat_rows if r.get('truncated')) / max(1, len(flat_rows)),
            'mean_turns': sum(float(r.get('turns') or 0) for r in flat_rows) / max(1, len(flat_rows)),
            'mean_supervised_tokens': (
                sum(len(r.get('response_token_ids') or []) for r in flat_rows) / max(1, len(flat_rows))),
            'group_rewards_sample': [[round(x, 4) for x in g] for g in grp_rewards[:8]],
            'loss': loss_val, 'absmean_advantage': adv_summary.get('absmean_advantage', 0.0),
            'zero_advantage_rows': adv_summary.get('zero_advantage_rows', 0.0),
            'rollout_time_s': t_roll, 'train_time_s': t_train, 'step_time_s': time.perf_counter() - t_step0,
        }
        with metrics_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print('TRAIN_STEP', json.dumps(rec), flush=True)
        sync()
        if step % args.eval_steps == 0 or step == args.steps:
            run_eval(step)

    metrics = [json.loads(line) for line in metrics_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    evs = [
        json.loads(line)
        for line in (out_dir / 'eval.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()
    ]
    summary = {
        'arm': args.arm, 'family': args.family, 'seed': args.seed, 'steps': len(metrics),
        'base_eval_pass_at_1': evs[0]['eval_pass_at_1'] if evs else 0.0,
        'final_eval_pass_at_1': evs[-1]['eval_pass_at_1'] if evs else 0.0,
        'final_eval_partial_reward': evs[-1]['eval_partial_reward'] if evs else 0.0,
        'eval_curve': evs,
        'last5_train_pass_rate': sum(r['train_pass_rate'] for r in metrics[-5:]) / max(1, len(metrics[-5:])),
        'mean_nondegenerate_group_rate': sum(r['nondegenerate_group_rate'] for r in metrics) / max(1, len(metrics)),
        'mean_truncated_rate': sum(r['rollout_truncated_rate'] for r in metrics) / max(1, len(metrics)),
        'mean_rollout_time_s': sum(r['rollout_time_s'] for r in metrics) / max(1, len(metrics)),
        'mean_train_time_s': sum(r['train_time_s'] for r in metrics) / max(1, len(metrics)),
        'total_wall_time_s': time.monotonic() - t_start,
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('ARM_DONE', json.dumps(summary), flush=True)
    rollout_train.close()
    rollout_eval.close()
    env.shutdown()
    twinkle.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
