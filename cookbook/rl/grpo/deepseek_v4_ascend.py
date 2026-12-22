# Copyright (c) ModelScope Contributors. All rights reserved.
r"""BF16 DeepSeek-V4 LoRA GRPO on a Ray Ascend cluster.

Start one Python driver. Every node needs the same immutable BF16 safetensors
snapshot at --model-dir. Each rollout replica uses TP × internal DP × PP NPUs on one node.
Size each replica for inference, FSDP for training, and host RAM for offload.

Four-node smoke test (16 NPUs per node), from the Ray head:
    RAY_ADDRESS=auto python cookbook/rl/grpo/deepseek_v4_ascend.py \
        --model-dir /shared/model --dataset-path /shared/train.jsonl \
        --npus 64 --npus-per-node 16 --actor-ep 32 --tp 8 --rollout-dp 2 \
        --prompts-per-step 32 --group-size 2 --max-new-tokens 64 --steps 2

For live curves, pass --tensorboard and run:
    tensorboard --logdir output/dsv4-grpo/tensorboard
"""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from peft import LoraConfig
from safetensors import safe_open

import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_logger
from twinkle.advantage import GRPOAdvantage
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams, ground_truth
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.model.transformers.weight_converters.deepseek_v4 import ATTENTION_ADAPTER_MODULES
from twinkle.preprocessor.llm import DAPOMathProcessor, GSM8KProcessor
from twinkle.processor.trajectory import response_positions
from twinkle.reward import DAPOMathAccuracyReward, GSM8KAccuracyReward
from twinkle.sampler import vLLMSampler
from twinkle.template.deepseek_v4 import DeepseekV4Template


def validate_snapshot(path, actor_ep=1):
    config = json.loads((path / 'config.json').read_text())
    if (config.get('model_type') != 'deepseek_v4' or config.get('quantization_config')
            or config.get('expert_dtype') not in (None, 'bf16', 'bfloat16')):
        raise ValueError('Expected an unquantized DeepSeek-V4 checkpoint.')
    experts = config.get('n_routed_experts', config.get('num_local_experts'))
    if experts is not None and experts % actor_ep:
        raise ValueError(f'The snapshot has {experts} routed experts, which cannot be split over {actor_ep} EP ranks.')
    # Inspect safetensors headers without materializing the model on the driver.
    index = path / 'model.safetensors.index.json'
    shards = set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    found_bf16 = False
    for shard in sorted(shards):
        with safe_open(str(path / shard), framework='pt') as f:
            for key in f.keys():
                dtype = f.get_slice(key).get_dtype()
                if dtype == 'BF16':
                    found_bf16 = True
                elif dtype != 'F32' and not (key.endswith('.tid2eid') and dtype in ('I32', 'I64')):
                    raise ValueError(f'Unexpected {dtype} weight {key} in {shard}.')
    if not found_bf16:
        raise ValueError('The snapshot contains no BF16 weights.')


def training_rows(responses, group_size, step):
    rows = []
    for group_key, response in enumerate(responses):
        if len(response.sequences) != group_size:
            raise RuntimeError('Incomplete GRPO group from the sampler.')
        for sample, seq in enumerate(response.sequences):
            if (seq.stop_reason not in ('stop', 'length') or seq.new_input_feature is None
                    or not seq.tokens or len(seq.logprobs or []) != len(seq.tokens)):
                raise RuntimeError('Rollout failed or returned incomplete token log probabilities.')
            positions = response_positions(seq.new_input_feature)
            labels = seq.new_input_feature['labels']
            if ([int(labels[i]) for i in positions] != list(seq.tokens)
                    or any(not lp or lp[0][0] != token for token, lp in zip(seq.tokens, seq.logprobs))):
                raise RuntimeError('Sampled token IDs, log probabilities and actor labels disagree.')
            rows.append(dict(seq.new_input_feature, episode_id=f'{step}-{group_key}-{sample}', group_key=group_key,
                             response_token_ids=seq.tokens,
                             response_positions=positions, stop_reason=seq.stop_reason, truncated=seq.stop_reason == 'length',
                             rollout_logps=[position[0][1] for position in seq.logprobs]))
    return rows


def _pad_actor_rows(rows):
    """Use one input width across ranks so V4 takes the same compressor branches in backward."""
    lengths = [len(row['input_ids']) for row in rows]
    width = max(lengths)
    for row, length in zip(rows, lengths, strict=True):
        if length == width:
            continue
        # These text-only trajectories already have next-token-aligned labels
        # and response positions. Append masked tokens without shifting either.
        if row.get('attention_mask') is None:
            row['attention_mask'] = [1] * length
        for field, fill in (('input_ids', 0), ('attention_mask', 0), ('labels', -100), ('completion_mask', 0),
                            ('loss_scale', 0.0), ('position_ids', 0)):
            values = row.get(field)
            if values is not None:
                values = values.tolist() if hasattr(values, 'tolist') else list(values)
                row[field] = values + [fill] * (width - length)
    return min(lengths), width


def save_rollouts(output_dir, step, policy_version, rows):
    """Publish one JSONL file per sampled step before training starts."""
    path = Path(output_dir) / 'rollouts' / f'step-{step}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        with pending.open('w', encoding='utf-8') as stream:
            for row in rows:
                record = {
                    'step': step,
                    'policy_version': policy_version,
                    'episode_id': row['episode_id'],
                    'group_key': row['group_key'],
                    'messages': row['messages'],
                    'ground_truth': ground_truth(row),
                    'reward': row['rewards']['orm']['accuracy'],
                    'stop_reason': row['stop_reason'],
                    'response_token_ids': row['response_token_ids'],
                    'rollout_logps': row['rollout_logps'],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        pending.replace(path)
    return path


def write_tensorboard_step(writer, record, rows, rewards):
    step = record['step']
    for key, value in record['actor'].items():
        # TrainMetric also returns display strings such as "2.3 iters/s".
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            continue
        writer.add_scalar(f'actor/{key}', scalar, step)
    groups = {}
    for row, reward in zip(rows, rewards, strict=True):
        groups.setdefault(row['group_key'], set()).add(reward)
    writer.add_scalar('rollout/mean_reward', sum(rewards) / len(rows), step)
    writer.add_scalar('rollout/mixed_reward_group_fraction', sum(len(g) > 1 for g in groups.values()) / len(groups), step)
    writer.add_scalar('rollout/mean_response_tokens', sum(len(row['response_token_ids']) for row in rows) / len(rows), step)
    writer.add_scalar('rollout/truncated_fraction', sum(row['stop_reason'] == 'length' for row in rows) / len(rows), step)
    for phase in ('sample', 'train', 'sync', 'step'):
        writer.add_scalar(f'time/{phase}_seconds', record[f'{phase}_seconds'], step)
    writer.flush()


def build_actor(model_id, actor_mesh, template, args):
    actor = TransformersModel(model_id=model_id, model_cls='DeepseekV4ForCausalLM', device_mesh=actor_mesh,
                              remote_group='actor', mixed_precision='bf16', dtype='bfloat16',
                              strategy='native_fsdp', memory_efficient_init=True, attn_implementation='eager',
                              fsdp_config={'expert_parallel': {'enabled': actor_mesh.ep_size > 1, 'ep_size': actor_mesh.ep_size}})
    attention = [name for name in ATTENTION_ADAPTER_MODULES if name in args.lora_targets]
    target_modules = r'model\.layers\.\d+\.self_attn\.(' + '|'.join(attention) + ')' if attention else []
    expert_parameters = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'] if 'experts' in args.lora_targets else None
    config = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, base_model_name_or_path=model_id,
                        target_modules=target_modules, target_parameters=expert_parameters)
    actor.add_adapter_to_model('default', config)
    actor.set_optimizer('AdamW', lr=1e-5, foreach=False)
    actor.set_loss('GRPOLoss', beta=0.0)
    actor.set_processor('InputProcessor', padding_free=False)
    actor.set_template(template, model_id=model_id, enable_thinking=False, max_length=args.max_model_len)
    return actor


def sync_initial_weights(manager, sampler, *, colocate, resumed):
    if colocate:
        sampler.sleep(level=1)
    manager.sync_weights(merge_and_sync=False)
    # Fresh adapters have zero delta. Resume must install the saved adapter before sampling.
    if resumed:
        if colocate:
            sampler.sleep(level=1)
        manager.sync_weights(merge_and_sync=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--dataset-format', choices=['gsm8k', 'dapo-math'], default='gsm8k')
    parser.add_argument('--dataset-path', type=Path, help='Local training JSONL or parquet matching --dataset-format.')
    parser.add_argument('--npus', type=int, required=True)
    parser.add_argument('--npus-per-node', type=int, required=True)
    parser.add_argument('--mode', choices=['colocate', 'standalone'], default='colocate',
                        help='Standalone assigns half the nodes to training and half to rollout.')
    parser.add_argument('--rollout-dp', type=int, default=1, help='Internal DP size per vLLM instance.')
    parser.add_argument('--lora-targets', nargs='+', choices=[*ATTENTION_ADAPTER_MODULES, 'experts'],
                        default=[*ATTENTION_ADAPTER_MODULES, 'experts'],
                        help='Actor LoRA targets. experts selects both routed expert matrices.')
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--lora-alpha', type=int, default=16)
    parser.add_argument('--save-every', type=int, default=1)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--tensorboard', action='store_true', help='Write live curves to OUTPUT_DIR/tensorboard.')
    parser.add_argument('--tp', type=int, required=True)
    parser.add_argument('--pp', type=int, default=1, help='Pipeline stages per rollout replica.')
    parser.add_argument('--actor-ep', type=int, default=1,
                        help='Actor expert parallel size. Must divide the NPU count and routed expert count.')
    parser.add_argument('--rollout-memory-utilization', type=float, default=0.7)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--prompts-per-step', type=int,
                        help='Number of GRPO prompts per update. Defaults to the actor NPU count. '
                             'Use actor NPUs / group-size for one training sequence per actor rank.')
    parser.add_argument('--max-new-tokens', type=int, default=1024,
                        help='Maximum generated tokens per response (use 64 for a short smoke test).')
    parser.add_argument('--max-prompt-tokens', type=int,
                        help='Cap the templated prompt in tokens (left truncation). Context size is this cap plus '
                             '--max-new-tokens. If omitted, use the original 2048-token context.')
    parser.add_argument('--output-dir', default='output/dsv4-grpo',
                        help='Save checkpoints, scored rollouts, and per-update metrics here.')
    args = parser.parse_args()
    colocate = args.mode == 'colocate'
    if not colocate and (args.npus_per_node < 1 or args.npus % (2 * args.npus_per_node)):
        parser.error('Standalone requires equal whole-node allocations for actor and rollout.')
    actor_npus = args.npus if colocate else args.npus // 2
    replica_npus = args.tp * args.pp * args.rollout_dp
    if (min(args.npus, args.npus_per_node, args.tp, args.pp, args.rollout_dp, args.steps, args.save_every,
            args.lora_rank, args.lora_alpha) < 1 or args.group_size < 2
            or actor_npus % replica_npus or args.npus_per_node % replica_npus):
        parser.error('Use positive sizes, group-size >= 2, and TP × PP × DP dividing each rollout allocation.')
    prompts_per_step = actor_npus if args.prompts_per_step is None else args.prompts_per_step
    sequences_per_step = prompts_per_step * args.group_size
    if prompts_per_step < 1 or sequences_per_step % actor_npus:
        parser.error('prompts-per-step * group-size must be divisible by actor NPU count.')
    if not 0 < args.rollout_memory_utilization <= 1:
        parser.error('rollout-memory-utilization must be in (0, 1].')
    if args.actor_ep < 1 or actor_npus % args.actor_ep:
        parser.error('actor-ep must be positive and divide npus.')
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
        parser.error('max-prompt-tokens must be positive.')
    args.max_model_len = 2048 if args.max_prompt_tokens is None else args.max_prompt_tokens + args.max_new_tokens
    if not 1 <= args.max_new_tokens < args.max_model_len:
        parser.error('max-new-tokens must be positive and leave room for the prompt; set --max-prompt-tokens.')
    if args.dataset_path is None:
        if args.dataset_format == 'dapo-math':
            parser.error('Pass --dataset-path pointing to the local DAPO-Math-17k parquet or JSONL.')
        dataset_meta = DatasetMeta('ms://modelscope/gsm8k', subset_name='main', split='train')
    else:
        dataset_path = args.dataset_path.expanduser().resolve()
        if not dataset_path.exists():
            parser.error(f'Local dataset not found: {dataset_path}')
        dataset_meta = DatasetMeta(dataset_id=str(dataset_path))
    path = args.model_dir.resolve(strict=True)
    validate_snapshot(path, args.actor_ep)
    model_id = str(path)
    ranks = list(range(actor_npus))
    rollout_ranks = ranks if colocate else list(range(actor_npus, args.npus))
    groups = [DeviceGroup('actor', ranks, 'NPU'),
              DeviceGroup('rollout', rollout_ranks, 'NPU', shared=colocate, gpus_per_worker=replica_npus)]
    twinkle.initialize(mode='ray', groups=groups, nproc_per_node=args.npus_per_node, lazy_collect=False)
    template = 'DeepseekV4Template'
    # Encode the prefix with its own budget; the sampler appends the completion using the full context budget.
    prompt_template = (DeepseekV4Template(model_id, max_length=args.max_prompt_tokens,
                                          truncation_strategy='left', enable_thinking=False)
                       if args.max_prompt_tokens is not None else None)
    actor_mesh = DeviceMesh.from_sizes(fsdp_size=actor_npus, ep_size=args.actor_ep, device_type='npu')
    replicas = len(rollout_ranks) // replica_npus
    rollout_mesh = DeviceMesh.from_sizes(dp_size=replicas, device_type='npu')
    dataset = Dataset(dataset_meta)
    if not len(dataset):
        raise ValueError('The training dataset is empty.')
    if args.dataset_format == 'dapo-math':
        dataset.map(DAPOMathProcessor())
        reward = DAPOMathAccuracyReward()
    else:
        dataset.map(GSM8KProcessor())
        reward = GSM8KAccuracyReward()
    advantage = GRPOAdvantage(num_generations=args.group_size, scale_rewards='group')
    sampling = SamplingParams(max_tokens=args.max_new_tokens, num_samples=args.group_size, logprobs=1)
    logger = get_logger()
    logger.info('mode=%s actor_npus=%d ep=%d rollout_replicas=%d tp=%d pp=%d internal_dp=%d',
                args.mode, actor_npus, args.actor_ep, replicas, args.tp, args.pp, args.rollout_dp)
    with ExitStack() as resources:
        actor = build_actor(model_id, actor_mesh, template, args)
        resources.callback(actor.close)
        progress = (actor.resume_from_checkpoint(str(args.resume), adapter_name='default') if args.resume else {})
        writer = None
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer = resources.enter_context(SummaryWriter(
                log_dir=str(Path(args.output_dir) / 'tensorboard'), purge_step=progress.get('cur_step', 0) + 1))
        if colocate:
            actor.offload_to_cpu()
        sampler = vLLMSampler(model_id=model_id, device_mesh=rollout_mesh, remote_group='rollout',
                              engine_args=dict(dtype='bfloat16', tensor_parallel_size=args.tp,
                                               pipeline_parallel_size=args.pp, data_parallel_size=args.rollout_dp,
                                               enable_expert_parallel=args.rollout_dp > 1,
                                               lora_target_modules=[ATTENTION_ADAPTER_MODULES.get(n, n) for n in args.lora_targets],
                                               enable_lora=True, max_loras=1, max_lora_rank=args.lora_rank,
                                               enable_mixed_moe_lora_format=True, enable_sleep_mode=colocate,
                                               gpu_memory_utilization=args.rollout_memory_utilization,
                                               enforce_eager=True, max_model_len=args.max_model_len, block_size=128,
                                               enable_prefix_caching=False,
                                               additional_config={'weight_nz_mode': 0, 'enable_fused_mc2': 0,
                                                                  'rl_config': {'enabled': True}}))
        resources.callback(sampler.close)
        sampler.set_template(template, model_id=model_id, enable_thinking=False, max_length=args.max_model_len)
        manager = CheckpointEngineManager(model=actor, sampler=sampler, mode=args.mode, sleep_level=int(colocate))
        resources.callback(manager.close)
        manager.load_state_dict(progress.get('component_states', {}).get('publisher'))
        sync_initial_weights(manager, sampler, colocate=colocate, resumed=args.resume is not None)
        version = manager.version()
        consumed = progress.get('consumed_train_samples', 0)
        for step in range(progress.get('cur_step', 0), args.steps):
            step_start = perf_counter()
            prompts = [dataset[(consumed + i) % len(dataset)] for i in range(prompts_per_step)]
            if prompt_template is not None:
                prompts = [prompt_template.encode_prompt(prompt, backend='vllm') for prompt in prompts]
            logger.info('step=%d stage=rollout_sample published_version=%d', step + 1, version)
            sample_start = perf_counter()
            responses = sampler.sample(prompts, sampling)
            sample_seconds = perf_counter() - sample_start
            if len(responses) != len(prompts):
                raise RuntimeError('Missing GRPO prompt responses.')
            rows = training_rows(responses, args.group_size, step)
            consumed += len(prompts)
            rewards = reward(rows)
            for row, value in zip(rows, rewards, strict=True):
                row['rewards'] = {'orm': {'accuracy': value}}
            rollout_path = save_rollouts(args.output_dir, step + 1, version, rows)
            logger.info('Saved %d rollout samples to %s', len(rows), rollout_path)
            if colocate:
                sampler.sleep(level=1)
                actor.reload_to_gpu()
            rows, _ = advantage(rows)
            shortest, actor_width = _pad_actor_rows(rows)
            logger.info('step=%d stage=forward_backward min_seq_len=%d actor_seq_len=%d', step + 1, shortest,
                        actor_width)
            train_start = perf_counter()
            actor.forward_backward(inputs=rows, micro_batch_size=1)
            logger.info('step=%d stage=optimizer_step', step + 1)
            actor.clip_grad_and_step()
            train_seconds = perf_counter() - train_start
            actor_metrics = actor.calculate_metric(is_training=True)
            if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
                actor.save(f'step-{step + 1}', output_dir=args.output_dir, adapter_name='default',
                           save_optimizer=True, consumed_train_samples=consumed,
                           component_states={'publisher': manager.state_dict()})
            if colocate:
                actor.offload_to_cpu()
            logger.info('step=%d stage=sync_weights', step + 1)
            sync_start = perf_counter()
            manager.sync_weights(merge_and_sync=False)
            sync_seconds = perf_counter() - sync_start
            version = manager.version()
            metrics_dir = Path(args.output_dir) / 'metrics'
            metrics_dir.mkdir(parents=True, exist_ok=True)
            record = dict(step=step + 1, actor=actor_metrics, sample_seconds=sample_seconds,
                          train_seconds=train_seconds, sync_seconds=sync_seconds, step_seconds=perf_counter() - step_start)
            with TemporaryDirectory(dir=metrics_dir) as tmp:
                pending = Path(tmp) / f'step-{step + 1}.json'
                pending.write_text(json.dumps(record), encoding='utf-8')
                pending.replace(metrics_dir / pending.name)
            if writer is not None:
                write_tensorboard_step(writer, record, rows, rewards)
            logger.info('step=%s published_version=%s accuracy=%.4f', step + 1, version,
                        sum(rewards) / len(rewards))


if __name__ == '__main__':
    main()
