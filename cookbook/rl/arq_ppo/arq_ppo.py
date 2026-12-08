"""Single-rollout ARQ-PPO training on shared multi-turn tool tasks.

The example deliberately uses a small local environment so the complete path
can be exercised without an external service.  The policy emits a tool call,
the environment returns a turn reward/done, Twinkle records one outcome per
assistant action, and the shared LM head is read at each action's V/Q
boundaries.
"""

import os
import random
import time
from pathlib import Path
from typing import Any

import json
from benchmark_env import (
    ENV_NAME,
    MAX_TURNS,
    REWARD_MAX,
    assert_split_disjoint,
    eval_set_digest,
    finalize_rollout_rewards,
    make_env,
    make_eval_prompts,
    make_sampled_prompts,
    summarize_rollouts,
)

import twinkle
import torch
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
from twinkle.arq_ppo import ARQPPOTrainer
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.model import TransformersModel
from twinkle.sampler import TransformersSampler, vLLMSampler
from twinkle.template import Qwen3_5Template, Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

logger = get_logger()


MODEL_ID = os.environ.get("ARQ_MODEL_ID", "ms://Qwen/Qwen3-0.6B")
DEVICE_TYPE = os.environ.get("ARQ_DEVICE_TYPE", "NPU")
POLICY_DEVICES = int(os.environ.get("ARQ_POLICY_DEVICES", "1"))
FSDP_SIZE = int(os.environ.get("ARQ_FSDP_SIZE", "1"))
SAMPLER_BACKEND = os.environ.get("ARQ_SAMPLER_BACKEND", "vllm")
SAMPLER_DEVICES = int(os.environ.get("ARQ_SAMPLER_DEVICES", "1")) if SAMPLER_BACKEND == "vllm" else 0
NUM_DEVICES = POLICY_DEVICES + SAMPLER_DEVICES

BATCH_PROMPTS = int(os.environ.get("ARQ_BATCH_PROMPTS", "4"))
MAX_NEW_TOKENS = int(os.environ.get("ARQ_MAX_NEW_TOKENS", "96"))
MAX_LENGTH = int(os.environ.get("ARQ_MAX_LENGTH", "2048"))
MAX_STEPS = int(os.environ.get("ARQ_MAX_STEPS", "50"))
MICRO_BATCH_SIZE = int(os.environ.get("ARQ_MICRO_BATCH_SIZE", "1"))
PPO_EPOCHS = int(os.environ.get("ARQ_PPO_EPOCHS", "2"))
LEARNING_RATE = float(os.environ.get("ARQ_LEARNING_RATE", "1e-5"))
EVAL_SIZE = int(os.environ.get("ARQ_EVAL_SIZE", "64"))
EVAL_REPEATS = int(os.environ.get("ARQ_EVAL_REPEATS", "3"))
EVAL_SEED = int(os.environ.get("ARQ_EVAL_SEED", "99102026"))
EVAL_BASE = os.environ.get("ARQ_EVAL_BASE", "1").lower() not in {"0", "false", "no"}
VLLM_MEMORY_UTILIZATION = float(os.environ.get("ARQ_VLLM_MEMORY_UTILIZATION", "0.65"))

TEMPERATURE = float(os.environ.get("ARQ_TEMPERATURE", "0.8"))
VALUE_TEMPERATURE = float(os.environ.get("ARQ_VALUE_TEMPERATURE", "1.0"))
SEED = int(os.environ.get("ARQ_SEED", "42"))
METRICS_PATH = os.environ.get("ARQ_METRICS_PATH", "arq-ppo-metrics.jsonl")
ADAPTER_NAME = "default"

POSITIVE_TOKEN = os.environ.get("ARQ_POSITIVE_TOKEN", "<|vision_start|>")
NEGATIVE_TOKEN = os.environ.get("ARQ_NEGATIVE_TOKEN", "<|vision_end|>")


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    assert_split_disjoint(
        train_seed=SEED,
        eval_seed=EVAL_SEED,
        train_count=MAX_STEPS,
        eval_count=EVAL_SIZE,
    )
    if FSDP_SIZE <= 0 or POLICY_DEVICES % FSDP_SIZE:
        raise ValueError(
            f"ARQ_FSDP_SIZE must be a positive divisor of ARQ_POLICY_DEVICES, got {FSDP_SIZE} and {POLICY_DEVICES}"
        )
    template_name = get_template_for_model(MODEL_ID)
    template_cls = Qwen3_5Template if template_name == "Qwen3_5Template" else Template
    groups = [DeviceGroup(name="policy", ranks=list(range(POLICY_DEVICES)), device_type=DEVICE_TYPE)]
    if SAMPLER_BACKEND == "vllm":
        groups.append(
            DeviceGroup(
                name="sampler",
                ranks=list(range(POLICY_DEVICES, NUM_DEVICES)),
                device_type=DEVICE_TYPE,
            )
        )
    policy_mesh = DeviceMesh.from_sizes(
        world_size=POLICY_DEVICES,
        fsdp_size=FSDP_SIZE,
        dp_size=POLICY_DEVICES // FSDP_SIZE,
    )
    sampler_mesh = (
        DeviceMesh.from_sizes(world_size=SAMPLER_DEVICES, dp_size=SAMPLER_DEVICES) if SAMPLER_DEVICES else None
    )
    if SAMPLER_BACKEND == "transformers" and NUM_DEVICES == 1:
        twinkle.initialize(mode="local", global_device_mesh=policy_mesh)
    else:
        twinkle.initialize(mode="ray", nproc_per_node=NUM_DEVICES, groups=groups, lazy_collect=False)

    rollout_template = template_cls(
        MODEL_ID,
        max_length=MAX_LENGTH,
        enable_thinking=False,
    )
    rollout_template.truncation_strategy = "delete"
    policy = TransformersModel(
        model_id=MODEL_ID,
        device_mesh=policy_mesh,
        remote_group="policy",
    )
    arq = ARQPPOTrainer.attach(
        policy,
        rollout_template.tokenizer,
        positive_token=POSITIVE_TOKEN,
        negative_token=NEGATIVE_TOKEN,
        value_temperature=VALUE_TEMPERATURE,
        reward_max=REWARD_MAX,
        lora_targets=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        adapter_name=ADAPTER_NAME,
        lora_kwargs={
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
        },
    )
    policy.set_optimizer("AdamW", lr=LEARNING_RATE)
    policy.set_lr_scheduler("CosineAnnealingLR", T_max=MAX_STEPS, eta_min=0)
    policy.set_template(
        template_name,
        model_id=MODEL_ID,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )

    if SAMPLER_BACKEND == "vllm":
        sampler = vLLMSampler(
            model_id=MODEL_ID,
            engine_args={
                "gpu_memory_utilization": VLLM_MEMORY_UTILIZATION,
                "max_model_len": MAX_LENGTH,
                "max_lora_rank": 8,
                "enable_lora": True,
                "hf_overrides": arq.vllm_hf_overrides,
            },
            device_mesh=sampler_mesh,
            remote_group="sampler",
        )
        sampler.set_template(template_name, model_id=MODEL_ID, enable_thinking=False)
        checkpoint_manager = CheckpointEngineManager(model=policy, sampler=sampler)
    elif SAMPLER_BACKEND == "transformers":
        sampler = TransformersSampler(model=policy, template=rollout_template)
        checkpoint_manager = None
    else:
        raise ValueError(f"unknown ARQ_SAMPLER_BACKEND: {SAMPLER_BACKEND}")
    sampling_params = arq.sampling_params(
        max_tokens=MAX_NEW_TOKENS,
        logprobs=1,
        temperature=TEMPERATURE,
        top_p=0.95,
        seed=SEED,
    )
    rollout = MultiTurnRollout(
        sampler=sampler,
        template=rollout_template,
        sampling_params=sampling_params,
        max_turns=MAX_TURNS,
        max_trajectory_tokens=MAX_LENGTH,
        env=make_env(),
        stop_after_stuck_turns=2,
        seed=SEED,
        concurrency=1 if SAMPLER_BACKEND == "transformers" else None,
    )
    logger.info(get_device_placement())
    metrics_file = Path(METRICS_PATH)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("w", encoding="utf-8") as metrics_stream:
        value_token_ids = set(arq.value_token_ids)

        def sync_rollout_weights() -> None:
            if checkpoint_manager is not None:
                checkpoint_manager.sync_weights(merge_and_sync=False)
                sampler.reset_prefix_cache()

        def record_evaluation(label: str, rows: list[dict[str, Any]]) -> None:
            rows = finalize_rollout_rewards(rows)
            summary = summarize_rollouts(rows, value_token_ids)
            if summary["arq_value_token_hits"]:
                raise RuntimeError(
                    f"ARQ value tokens leaked into {label} rollout output: {summary['arq_value_token_hits']} hit(s)"
                )
            metrics = {
                "event": "eval",
                "algorithm": "arq_ppo",
                "phase": label,
                "env_name": ENV_NAME,
                "train_seed": SEED,
                "sampler_backend": SAMPLER_BACKEND,
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                "eval_repeats": EVAL_REPEATS,
                "eval_set_digest": eval_set_digest(seed=EVAL_SEED, count=EVAL_SIZE),
                **summary,
                "arq_positive_token_id": arq.value_token_ids[0],
                "arq_negative_token_id": arq.value_token_ids[1],
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("eval phase=%s summary=%s", label, summary)

        eval_prompts = make_eval_prompts(EVAL_SIZE, seed=EVAL_SEED, repeats=EVAL_REPEATS)
        sync_rollout_weights()
        if EVAL_BASE:
            record_evaluation("base", rollout(eval_prompts))

        for step in range(MAX_STEPS):
            step_started = time.monotonic()
            prompts = make_sampled_prompts(
                step,
                sample_count=BATCH_PROMPTS,
                seed=SEED,
                split="train",
            )
            if step > 0:
                sync_rollout_weights()

            trajectories = rollout(prompts)
            if not trajectories:
                logger.warning("step %s produced no trajectories", step)
                continue
            trajectories = finalize_rollout_rewards(trajectories)

            update = arq.train(
                trajectories,
                epochs=PPO_EPOCHS,
                micro_batch_size=MICRO_BATCH_SIZE,
                temperature=TEMPERATURE,
                seed=SEED + step,
            )
            trajectories = update.trajectories
            advantage_summary = update.advantage_summary
            train_losses = update.losses
            optimizer_steps = update.optimizer_steps

            rollout_summary = summarize_rollouts(trajectories, value_token_ids)
            if rollout_summary["arq_value_token_hits"]:
                raise RuntimeError(
                    "ARQ value tokens leaked into training rollout output: "
                    f"{rollout_summary['arq_value_token_hits']} hit(s)"
                )
            metrics = {
                **advantage_summary,
                **rollout_summary,
                "event": "train",
                "algorithm": "arq_ppo",
                "env_name": ENV_NAME,
                "train_seed": SEED,
                "sampler_backend": SAMPLER_BACKEND,
                "step": step,
                "unique_train_prompts": 1,
                "trajectories_per_update": BATCH_PROMPTS,
                "optimizer_epochs": PPO_EPOCHS,
                "optimizer_steps": optimizer_steps,
                "mean_train_loss": sum(train_losses) / len(train_losses) if train_losses else None,
                "arq_positive_token_id": arq.value_token_ids[0],
                "arq_negative_token_id": arq.value_token_ids[1],
                "step_seconds": time.monotonic() - step_started,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info(
                "step=%s rows=%s mean_reward=%.3f mean_turns=%.2f loss=%s advantage=%s",
                step,
                len(trajectories),
                metrics["mean_reward"],
                metrics["mean_turns"],
                metrics["mean_train_loss"],
                advantage_summary,
            )
            if (step + 1) % 10 == 0:
                policy.save(f"arq-ppo-checkpoint-{step + 1}")

        sync_rollout_weights()
        record_evaluation("trained", rollout(eval_prompts))

    policy.save("arq-ppo-final")


if __name__ == "__main__":
    main()
