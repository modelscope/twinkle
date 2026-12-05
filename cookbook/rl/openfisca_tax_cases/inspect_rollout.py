"""Inspect one multi-turn rollout without training."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import dotenv

from twinkle.data_format import SamplingParams
from twinkle.template import Qwen3_5Template, Template
from twinkle_agentic.rollout import MultiTurnRollout
from twinkle_client import init_twinkle_client
from twinkle_client.resources import RolloutResources
from twinkle_client.rollout import HTTPSampler

from .environment import OpenFiscaTaxEnv
from .tasks import task_row


dotenv.load_dotenv('.env')


def _tool_names(message: Dict[str, Any]) -> List[str]:
    names = []
    for call in message.get('tool_calls') or []:
        function = call.get('function') or {}
        names.append(function.get('name') or call.get('name') or call.get('tool_name') or '?')
    return names


def _message_preview(content: Any, limit: int) -> str:
    text = '' if content is None else str(content)
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[:limit] + '...'


def summarize(trajectory: Dict[str, Any], content_limit: int) -> Dict[str, Any]:
    messages = trajectory.get('messages') or []
    visible_messages = []
    for message in messages:
        visible_messages.append(
            {
                'role': message.get('role'),
                'tool_calls': _tool_names(message),
                'content': _message_preview(message.get('content'), content_limit),
            }
        )
    return {
        'episode_id': trajectory.get('episode_id'),
        'seed': trajectory.get('seed'),
        'stop_reason': trajectory.get('stop_reason'),
        'truncated': trajectory.get('truncated'),
        'turns': trajectory.get('turns'),
        'rewards': trajectory.get('rewards'),
        'error': trajectory.get('error'),
        'messages': visible_messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', default=os.environ.get('TWINKLE_MODEL_ID', 'Qwen/Qwen3.5-4B'))
    parser.add_argument('--template-model-id', default=os.environ.get('TWINKLE_TEMPLATE_MODEL_ID'))
    parser.add_argument('--template-name', choices=['Qwen3_5Template', 'Template'], default='Qwen3_5Template')
    parser.add_argument('--seed', type=int, default=100_001)
    parser.add_argument('--split', choices=['train', 'dev', 'test'], default='train')
    parser.add_argument('--max-turns', type=int, default=20)
    parser.add_argument('--max-tokens', type=int, default=448)
    parser.add_argument('--content-limit', type=int, default=500)
    parser.add_argument('--output')
    args = parser.parse_args()

    model_id = args.model_id if '://' in args.model_id else f'ms://{args.model_id}'
    template_model_id = args.template_model_id or args.model_id
    template_cls = Qwen3_5Template if args.template_name == 'Qwen3_5Template' else Template
    template = template_cls(model_id=template_model_id, max_length=8192, enable_thinking=False)
    template.truncation_strategy = 'delete'

    with RolloutResources(init_twinkle_client) as resources:
        client = resources.client
        sampler_handle = client.sampler(model_id)
        sampler_handle.set_template(args.template_name, enable_thinking=False)
        sampler = HTTPSampler(sampler_handle, template)
        env = resources.own_environment(OpenFiscaTaxEnv(max_sessions=8))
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
                    logprobs=1,
                    temperature=1.0,
                    top_p=0.95,
                ),
            )
        )
        trajectories = rollout([task_row(args.seed, args.split)])

    result = [summarize(trajectory, args.content_limit) for trajectory in trajectories]
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')


if __name__ == '__main__':
    main()
