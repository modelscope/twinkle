"""Train Qwen on the OpenFisca tax-benefit case environment."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import dotenv
from peft import LoraConfig

from twinkle import get_logger
from twinkle.advantage import GRPOAdvantage
from twinkle.data_format import SamplingParams
from twinkle.metric import CompletionRewardMetric
from twinkle.reward import FunctionWorker
from twinkle.template import Qwen3_5Template, Template
from twinkle_agentic.async_rl import StreamingDriver
from twinkle_agentic.rollout import MultiTurnRollout
from twinkle_client import init_twinkle_client
from twinkle_client.resources import RolloutResources
from twinkle_client.rollout import ClientCheckpointManager, HTTPSampler

from .environment import OpenFiscaTaxEnv
from .reward import EnvironmentReward
from .tasks import TaskRows


dotenv.load_dotenv('.env')
logger = get_logger()


def parse_args() -> argparse.Namespace:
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
    parser.add_argument('--train-count', type=int, default=int(os.environ.get('TWINKLE_TRAIN_COUNT', '256')))
    parser.add_argument('--max-steps', type=int, default=int(os.environ.get('TWINKLE_MAX_STEPS', '16')))
    parser.add_argument('--num-generations', type=int, default=4)
    parser.add_argument('--max-turns', type=int, default=20)
    parser.add_argument('--max-tokens', type=int, default=384)
    parser.add_argument('--temperature', type=float, default=1.1)
    parser.add_argument('--top-p', type=float, default=0.98)
    parser.add_argument('--seed', type=int, default=716)
    parser.add_argument(
        '--output-root',
        default=os.environ.get('TWINKLE_OPENFISCA_OUTPUT', 'output/openfisca-tax-cases'),
    )
    return parser.parse_args()


def _env_scores(facts: Dict[str, Any]) -> List[float]:
    scores = []
    for row in facts.get('scores') or []:
        orm = ((row.get('rewards') or {}).get('orm') or {})
        value = orm.get('env')
        scores.append(float(value) if value is not None else 0.0)
    return scores


def _reward_stats(scores: List[float]) -> Dict[str, float]:
    finite = [value for value in scores if math.isfinite(value)]
    return {
        'mean': round(statistics.fmean(finite), 6) if finite else 0.0,
        'std': round(statistics.pstdev(finite), 6) if len(finite) > 1 else 0.0,
        'pass_rate': (
            round(sum(value >= 1.0 - 1e-6 for value in finite) / len(finite), 6)
            if finite
            else 0.0
        ),
    }


def _completion_stats(facts: Dict[str, Any]) -> Dict[str, float]:
    truncated = [bool(value) for value in facts.get('truncated') or []]
    turns = [float(value) for value in facts.get('turns') or []]
    return {
        'truncated_rate': (
            round(sum(truncated) / len(truncated), 6)
            if truncated
            else 0.0
        ),
        'mean_turns': round(statistics.fmean(turns), 3) if turns else 0.0,
    }


def _jsonable(value: Any) -> Any:
    if hasattr(value, 'model_dump'):
        return value.model_dump()
    if hasattr(value, '__dict__'):
        return vars(value)
    return value


def _append_history(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')


def train(args: argparse.Namespace) -> None:
    if args.max_steps < 1:
        raise ValueError('max_steps must be positive')
    output_root = Path(args.output_root)
    history_path = output_root / 'training-metrics.jsonl'
    output_root.mkdir(parents=True, exist_ok=True)
    model_id = args.model_id
    template_model_id = args.template_model_id or args.model_id
    if '://' not in model_id:
        model_id = f'ms://{model_id}'
    adapter_name = f'openfisca-tax-{args.seed}'
    with RolloutResources(init_twinkle_client) as resources:
        client = resources.client
        model = client.model(model_id)
        model.add_adapter_to_model(
            adapter_name,
            LoraConfig(target_modules='all-linear', r=8, lora_alpha=32),
        )
        model.set_loss('GRPOLoss', epsilon=0.2, beta=0.0)
        model.set_optimizer('Adam', lr=2e-5, foreach=False)
        model.set_processor('InputProcessor', padding_free=False)
        model.set_template(args.template_name, enable_thinking=False)

        sampler_handle = client.sampler(model_id)
        sampler_handle.set_template(args.template_name, enable_thinking=False)
        template_cls = Qwen3_5Template if args.template_name == 'Qwen3_5Template' else Template
        template = template_cls(
            model_id=template_model_id,
            max_length=8192,
            enable_thinking=False,
        )
        template.truncation_strategy = 'delete'
        sampler = HTTPSampler(sampler_handle, template, adapter_name=adapter_name)
        env = resources.own_environment(OpenFiscaTaxEnv(max_sessions=64))
        rollout = resources.own_rollout(
            MultiTurnRollout(
                sampler=sampler,
                template=template,
                env=env,
                max_turns=args.max_turns,
                max_trajectory_tokens=8192,
                seed=args.seed,
                sampling_params=SamplingParams(
                    max_tokens=args.max_tokens,
                    num_samples=1,
                    logprobs=1,
                    temperature=args.temperature,
                    top_p=args.top_p,
                ),
            )
        )
        checkpoints = ClientCheckpointManager(model, sampler)
        checkpoints.sync_weights()
        rows = TaskRows('train', args.train_count, batch_size=args.num_generations)
        driver = resources.own_rollout(
            StreamingDriver(
                rows,
                rollout,
                batch_size=args.num_generations,
                num_generations=args.num_generations,
                checkpoint_manager=checkpoints,
                max_staleness=1,
                max_steps=None,
                orms=[FunctionWorker(EnvironmentReward())],
                orm_names=['env'],
            )
        )
        advantage = GRPOAdvantage(num_generations=args.num_generations)
        reward_metric = CompletionRewardMetric()
        started = time.monotonic()
        batches = 0
        for trajectory_rows, facts in driver:
            batches += 1
            rewards = _env_scores(facts)
            reward_metric.accumulate(
                completion_lengths=facts.get('response_lengths') or [],
                rewards={'env': rewards},
            )
            trajectory_rows, stats = advantage(trajectory_rows, scores=facts['scores'])
            if stats['zero_advantage_rows'] == 1.0:
                row = {
                    'batch': batches,
                    'optimizer_step': model.completed_step_calls,
                    'elapsed_seconds': round(time.monotonic() - started, 3),
                    'skipped': 'zero_advantage',
                    'reward': _reward_stats(rewards),
                    **_completion_stats(facts),
                    'response_lengths': facts.get('response_lengths') or [],
                }
                _append_history(history_path, row)
                logger.info('All case rewards are identical; skipping update: %s', row['reward'])
                reward_metric.reset()
                continue
            model.forward_backward(inputs=trajectory_rows, micro_batch_size=1)
            model.clip_grad_and_step(max_grad_norm=1.0)
            checkpoint = model.save(
                f'policy-step-{model.completed_step_calls}',
                adapter_name=adapter_name,
                save_optimizer=False,
            )
            checkpoints.sync_weights()
            train_metrics = _jsonable(model.calculate_metric(is_training=True))
            row = {
                'batch': batches,
                'optimizer_step': model.completed_step_calls,
                'elapsed_seconds': round(time.monotonic() - started, 3),
                'skipped': None,
                'reward': _reward_stats(rewards),
                **_completion_stats(facts),
                'response_lengths': facts.get('response_lengths') or [],
                'advantage_summary': stats,
                'train_metrics': train_metrics,
                'checkpoint': checkpoint.twinkle_path,
            }
            row.update(reward_metric.calculate())
            _append_history(history_path, row)
            reward_metric.reset()
            logger.info(
                'Published %s; step=%s reward=%s metrics=%s',
                sampler.adapter_path,
                model.completed_step_calls,
                row['reward'],
                train_metrics,
            )
            if model.completed_step_calls >= args.max_steps:
                break
        if model.completed_step_calls:
            final = model.save(
                f'openfisca-tax-{args.seed}-final',
                adapter_name=adapter_name,
                save_optimizer=False,
            )
            logger.info('Final LoRA: %s', final.twinkle_path)
            _append_history(
                history_path,
                {
                    'event': 'final',
                    'optimizer_steps': model.completed_step_calls,
                    'elapsed_seconds': round(time.monotonic() - started, 3),
                    'adapter_path': final.twinkle_path,
                    'driver_stats': driver.stats(),
                },
            )
        elif history_path.exists():
            _append_history(
                history_path,
                {
                    'event': 'final',
                    'optimizer_steps': 0,
                    'elapsed_seconds': round(time.monotonic() - started, 3),
                    'adapter_path': None,
                    'driver_stats': driver.stats(),
                },
            )
        # A fixed update budget can stop while the driver still owns prefetched episodes.
        # Give those rollouts enough time to finish and close before the resource scope
        # applies its shorter generic cleanup timeout.
        driver.close(timeout=300.0)
        logger.info('Optimizer updates: %s', model.completed_step_calls)
        if model.completed_step_calls < args.max_steps:
            raise RuntimeError(
                f'only {model.completed_step_calls} optimizer updates completed; '
                f'target was {args.max_steps}. Increase --train-count or lower --max-steps.'
            )


def main() -> None:
    train(parse_args())


if __name__ == '__main__':
    main()
