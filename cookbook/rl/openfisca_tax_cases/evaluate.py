"""Evaluate one policy adapter on held-out OpenFisca cases."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Any, Dict, List

import dotenv

from twinkle.data_format import SamplingParams
from twinkle.template import Qwen3_5Template, Template
from twinkle_agentic.rollout import MultiTurnRollout
from twinkle_client import init_twinkle_client
from twinkle_client.resources import RolloutResources
from twinkle_client.rollout import HTTPSampler

from .environment import OpenFiscaTaxEnv
from .tasks import evaluation_row, generate_case, split_seeds


dotenv.load_dotenv('.env')


def _tool_payload(content: Any) -> Dict[str, Any]:
    if not isinstance(content, str):
        return {}
    text = content[len('Error: '):] if content.startswith('Error: ') else content
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _receipt(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    for message in reversed(trajectory.get('messages') or []):
        if message.get('role') != 'tool':
            continue
        receipt = _tool_payload(message.get('content')).get('receipt')
        if isinstance(receipt, dict):
            return receipt
    return {}


def _episode_summary(
    seed: int,
    trajectory: Dict[str, Any],
    split: str = 'dev',
) -> Dict[str, Any]:
    receipt = _receipt(trajectory)
    checks = receipt.get('checks') or {}
    score = float((trajectory.get('rewards') or {}).get('env') or 0.0)
    case = generate_case(seed, split)
    return {
        'seed': seed,
        'target_variable': case.target_variable,
        'task_family': case.task_family,
        'score': score,
        'passed': bool(receipt.get('passed')),
        'turns': int(trajectory.get('turns') or 0),
        'truncated': bool(trajectory.get('truncated')),
        'stop_reason': trajectory.get('stop_reason'),
        'failed_checks': sorted(key for key, value in checks.items() if not value),
        'reasons': list(receipt.get('reasons') or []),
        'submitted': bool(receipt),
    }


def _failure_counts(episodes: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for episode in episodes:
        if not episode['submitted']:
            counts['no_submission'] += 1
        for check in episode['failed_checks']:
            counts[check] += 1
        if episode['truncated']:
            counts['truncated'] += 1
    return dict(sorted(counts.items()))


def evaluate_rollout(
    rollout: MultiTurnRollout,
    split: str = 'dev',
    count: int = 10,
    batch_size: int = 8,
) -> Dict[str, Any]:
    seeds = split_seeds(split, count)
    trajectories: List[Dict[str, Any]] = []
    for start in range(0, len(seeds), batch_size):
        trajectories.extend(
            rollout([
                evaluation_row(seed, split)
                for seed in seeds[start:start + batch_size]
            ])
        )
    scores = [float((trajectory.get('rewards') or {}).get('env') or 0.0) for trajectory in trajectories]
    turns = [float(trajectory.get('turns') or 0) for trajectory in trajectories]
    truncated = [bool(trajectory.get('truncated')) for trajectory in trajectories]
    episodes = [
        _episode_summary(seed, trajectory, split)
        for seed, trajectory in zip(seeds, trajectories, strict=True)
    ]
    return {
        'split': split,
        'count': count,
        'mean_reward': round(sum(scores) / len(scores), 6) if scores else 0.0,
        'pass_rate': (
            round(sum(episode['passed'] for episode in episodes) / len(episodes), 6)
            if episodes
            else 0.0
        ),
        'avg_turns': round(sum(turns) / len(turns), 3) if turns else 0.0,
        'truncated_rate': (
            round(sum(truncated) / len(truncated), 6)
            if truncated
            else 0.0
        ),
        'failure_counts': _failure_counts(episodes),
        'episodes': episodes,
        'scores': scores,
        'seeds': seeds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', default=os.environ.get('TWINKLE_MODEL_ID', 'Qwen/Qwen3.5-4B'))
    parser.add_argument(
        '--template-model-id',
        default=os.environ.get('TWINKLE_TEMPLATE_MODEL_ID'),
        help='Tokenizer/template model id or local model directory. Defaults to --model-id.',
    )
    parser.add_argument(
        '--template-name',
        default=os.environ.get('TWINKLE_TEMPLATE_NAME', 'Qwen3_5Template'),
        choices=['Qwen3_5Template', 'Template'],
    )
    parser.add_argument('--adapter-path', required=True)
    parser.add_argument('--split', choices=['train', 'dev', 'test'], default='test')
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--max-turns', type=int, default=20)
    parser.add_argument('--max-tokens', type=int, default=384)
    parser.add_argument('--output')
    args = parser.parse_args()

    model_id = args.model_id
    template_model_id = args.template_model_id or args.model_id
    if '://' not in model_id:
        model_id = f'ms://{model_id}'
    with RolloutResources(init_twinkle_client) as resources:
        client = resources.client
        sampler_handle = client.sampler(model_id)
        sampler_handle.set_template(args.template_name, enable_thinking=False)
        template_cls = Qwen3_5Template if args.template_name == 'Qwen3_5Template' else Template
        template = template_cls(model_id=template_model_id, max_length=8192, enable_thinking=False)
        template.truncation_strategy = 'delete'
        sampler = HTTPSampler(sampler_handle, template)
        sampler.adapter_path = args.adapter_path
        env = resources.own_environment(OpenFiscaTaxEnv(max_sessions=64))
        rollout = resources.own_rollout(
            MultiTurnRollout(
                sampler=sampler,
                template=template,
                env=env,
                max_turns=args.max_turns,
                max_trajectory_tokens=8192,
                seed=716,
                sampling_params=SamplingParams(
                    max_tokens=args.max_tokens,
                    num_samples=1,
                    temperature=1.0,
                    top_p=0.95,
                ),
            )
        )
        result = evaluate_rollout(rollout, args.split, args.count)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')


if __name__ == '__main__':
    main()
