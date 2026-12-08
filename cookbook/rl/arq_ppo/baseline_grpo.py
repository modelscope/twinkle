"""GRPO baseline for the ARQ-PPO shared environment experiment.

Each update samples one task four times so every ARM method processes the same
task schedule. Advantages come from the rollout's ``rewards.env`` values; no
ORM score is synthesized for this environment.
"""

import os
import random
import time
from pathlib import Path
from typing import Any

import json
from arq_ppo import (
    DEVICE_TYPE,
    ENV_NAME,
    EVAL_BASE,
    EVAL_REPEATS,
    EVAL_SEED,
    EVAL_SIZE,
    FSDP_SIZE,
    LEARNING_RATE,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    MAX_STEPS,
    MAX_TURNS,
    MICRO_BATCH_SIZE,
    MODEL_ID,
    NEGATIVE_TOKEN,
    POLICY_DEVICES,
    POSITIVE_TOKEN,
    PPO_EPOCHS,
    REWARD_MAX,
    SAMPLER_BACKEND,
    SAMPLER_DEVICES,
    SEED,
    TEMPERATURE,
    VALUE_TEMPERATURE,
    VLLM_MEMORY_UTILIZATION,
    assert_split_disjoint,
    eval_set_digest,
    finalize_rollout_rewards,
    make_env,
    make_eval_prompts,
    make_sampled_prompts,
    summarize_rollouts,
)
from peft import LoraConfig

import twinkle
import torch
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
from twinkle.advantage import GRPOAdvantage
from twinkle.arq import ARQConfig
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.sampler import TransformersSampler, vLLMSampler
from twinkle.template import Qwen3_5Template, Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

logger = get_logger()

ARQ_PPO_EPOCHS = PPO_EPOCHS
GROUP_SIZE = 4
METRICS_PATH = os.environ.get("ARQ_GRPO_METRICS_PATH", "arq-grpo-metrics.jsonl")
NUM_DEVICES = POLICY_DEVICES + SAMPLER_DEVICES


class BenchmarkTransformersSampler(TransformersSampler):
    """Declare the template backend consumed by MultiTurnRollout."""

    template_backend = "transformers"


def _validate_configuration() -> None:
    if "Qwen3-0.6B" not in MODEL_ID:
        raise ValueError(
            "baseline_grpo.py requires Qwen3-0.6B so it shares the ARQ-PPO model; "
            f"ARQ_MODEL_ID resolved to {MODEL_ID!r}"
        )
    if SAMPLER_BACKEND == "vllm" and SAMPLER_DEVICES < 1:
        raise ValueError("vLLM GRPO requires at least one sampler device")
    if SAMPLER_BACKEND == "transformers" and (POLICY_DEVICES != 1 or SAMPLER_DEVICES != 0):
        raise ValueError("transformers GRPO requires one policy device and no sampler device")
    if SAMPLER_BACKEND not in {"vllm", "transformers"}:
        raise ValueError(f"unknown ARQ_SAMPLER_BACKEND: {SAMPLER_BACKEND}")
    if FSDP_SIZE <= 0 or POLICY_DEVICES % FSDP_SIZE:
        raise ValueError(
            f"ARQ_FSDP_SIZE must be a positive divisor of ARQ_POLICY_DEVICES, got {FSDP_SIZE} and {POLICY_DEVICES}"
        )
    if POLICY_DEVICES > GROUP_SIZE:
        raise ValueError(
            "ARQ_POLICY_DEVICES must not exceed GROUP_SIZE; the complete four-row "
            "group has to fit in one optimizer batch"
        )


def make_grpo_prompts(step: int) -> list[dict[str, Any]]:
    """Duplicate one train prompt into four independently seeded GRPO samples."""
    return make_sampled_prompts(
        step,
        sample_count=GROUP_SIZE,
        seed=SEED,
        split="train",
    )


def summarize_grpo_rollouts(
    rows: list[dict[str, Any]],
    value_token_ids: set[int],
) -> dict[str, Any]:
    """Use the shared evaluator while making the GRPO env reward explicit."""
    summary = summarize_rollouts(rows, value_token_ids)
    env_rewards = []
    for row in rows:
        reward = (row.get("rewards") or {}).get("env")
        if reward is None:
            # A trajectory with no tool call carries no env signal.  Report its
            # turn-reward sum (normally zero) without fabricating an env score;
            # GRPOAdvantage separately applies its documented unscored-row rule.
            reward = sum(row.get("arq_turn_rewards") or ())
        env_rewards.append(float(reward))
    summary["mean_reward"] = sum(env_rewards) / len(env_rewards)
    summary["env_rewards"] = env_rewards
    return summary


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    _validate_configuration()
    assert_split_disjoint(
        train_seed=SEED,
        eval_seed=EVAL_SEED,
        train_count=MAX_STEPS,
        eval_count=EVAL_SIZE,
    )

    template_name = get_template_for_model(MODEL_ID)
    template_cls = Qwen3_5Template if template_name == "Qwen3_5Template" else Template
    groups = [
        DeviceGroup(
            name="policy",
            ranks=list(range(POLICY_DEVICES)),
            device_type=DEVICE_TYPE,
        )
    ]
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
        twinkle.initialize(
            mode="ray",
            nproc_per_node=NUM_DEVICES,
            groups=groups,
            lazy_collect=False,
        )

    policy = TransformersModel(
        model_id=MODEL_ID,
        device_mesh=policy_mesh,
        remote_group="policy",
    )
    policy.add_adapter_to_model(
        "default",
        LoraConfig(
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            modules_to_save=["lm_head"],
        ),
        gradient_accumulation_steps=1,
    )
    policy.set_optimizer("AdamW", lr=LEARNING_RATE)
    policy.set_lr_scheduler("CosineAnnealingLR", T_max=MAX_STEPS, eta_min=0)
    policy.set_loss("GRPOLoss", epsilon=0.2)
    policy.set_processor(InputProcessor, padding_free=False)
    policy.set_template(
        template_name,
        model_id=MODEL_ID,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )

    rollout_template = template_cls(
        MODEL_ID,
        max_length=MAX_LENGTH,
        enable_thinking=False,
    )
    rollout_template.truncation_strategy = "delete"
    arq = ARQConfig.from_tokenizer(
        rollout_template.tokenizer,
        positive_token=POSITIVE_TOKEN,
        negative_token=NEGATIVE_TOKEN,
        value_temperature=VALUE_TEMPERATURE,
        reward_max=REWARD_MAX,
    )
    if SAMPLER_BACKEND == "vllm":
        sampler = vLLMSampler(
            model_id=MODEL_ID,
            engine_args={
                "gpu_memory_utilization": VLLM_MEMORY_UTILIZATION,
                "max_model_len": MAX_LENGTH,
                "max_lora_rank": 8,
                "enable_lora": True,
                "hf_overrides": {"tie_word_embeddings": False},
            },
            device_mesh=sampler_mesh,
            remote_group="sampler",
        )
        sampler.set_template(
            template_name,
            model_id=MODEL_ID,
            enable_thinking=False,
        )
        checkpoint_manager = CheckpointEngineManager(model=policy, sampler=sampler)
    else:
        sampler = BenchmarkTransformersSampler(model=policy, template=rollout_template)
        checkpoint_manager = None
    sampling_params = arq.mask_sampling_params(
        SamplingParams(
            max_tokens=MAX_NEW_TOKENS,
            num_samples=1,
            logprobs=1,
            temperature=TEMPERATURE,
            top_p=0.95,
            seed=SEED,
        )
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
    advantage = GRPOAdvantage(
        num_generations=GROUP_SIZE,
        scale_rewards="group",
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
            summary = summarize_grpo_rollouts(rows, value_token_ids)
            if summary["arq_value_token_hits"]:
                raise RuntimeError(
                    f"ARQ value tokens leaked into GRPO {label} rollout output: "
                    f"{summary['arq_value_token_hits']} hit(s)"
                )
            metrics = {
                "event": "eval",
                "algorithm": "grpo",
                "phase": label,
                "env_name": ENV_NAME,
                "train_seed": SEED,
                "sampler_backend": SAMPLER_BACKEND,
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                "eval_repeats": EVAL_REPEATS,
                "eval_set_digest": eval_set_digest(seed=EVAL_SEED, count=EVAL_SIZE),
                **summary,
                "arq_positive_token_id": arq.positive_token_id,
                "arq_negative_token_id": arq.negative_token_id,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("eval algorithm=grpo phase=%s summary=%s", label, summary)

        eval_prompts = make_eval_prompts(EVAL_SIZE, seed=EVAL_SEED, repeats=EVAL_REPEATS)
        sync_rollout_weights()
        if EVAL_BASE:
            record_evaluation("base", rollout(eval_prompts))

        for step in range(MAX_STEPS):
            step_started = time.monotonic()
            prompts = make_grpo_prompts(step)
            if step > 0:
                sync_rollout_weights()

            trajectories = rollout(prompts)
            if len(trajectories) != GROUP_SIZE:
                raise RuntimeError(
                    f"GRPO step {step} produced {len(trajectories)} trajectories; "
                    f"expected one complete group of {GROUP_SIZE}"
                )
            trajectories = finalize_rollout_rewards(trajectories)

            trajectories, advantage_summary = advantage(trajectories)
            if advantage_summary.get("unscored_orm_rows") != GROUP_SIZE:
                raise RuntimeError(
                    "GRPO CountingEnv baseline must not carry ORM scores; expected "
                    f"{GROUP_SIZE} empty ORM rows, got {advantage_summary}"
                )

            old_logps = [row["old_logps"] for row in trajectories]
            row_advantages = [row["advantages"] for row in trajectories]
            train_losses = []
            optimizer_steps = 0
            for _ in range(ARQ_PPO_EPOCHS):
                order = list(range(len(trajectories)))
                random.shuffle(order)
                for start in range(0, len(order), GROUP_SIZE):
                    selected = order[start : start + GROUP_SIZE]
                    outputs = policy.forward_backward(
                        inputs=[trajectories[index] for index in selected],
                        old_logps=[old_logps[index] for index in selected],
                        advantages=[row_advantages[index] for index in selected],
                        micro_batch_size=MICRO_BATCH_SIZE,
                        temperature=TEMPERATURE,
                    )
                    policy.clip_grad_and_step()
                    optimizer_steps += 1
                    loss = outputs.get("loss")
                    if loss is not None:
                        train_losses.append(float(loss.detach().cpu() if hasattr(loss, "detach") else loss))

            rollout_summary = summarize_grpo_rollouts(trajectories, value_token_ids)
            if rollout_summary["arq_value_token_hits"]:
                raise RuntimeError(
                    "ARQ value tokens leaked into GRPO training rollout output: "
                    f"{rollout_summary['arq_value_token_hits']} hit(s)"
                )
            metrics = {
                "event": "train",
                "algorithm": "grpo",
                "env_name": ENV_NAME,
                "train_seed": SEED,
                "sampler_backend": SAMPLER_BACKEND,
                "step": step,
                "unique_train_prompts": 1,
                "group_size": GROUP_SIZE,
                "ppo_epochs": ARQ_PPO_EPOCHS,
                "optimizer_steps": optimizer_steps,
                **advantage_summary,
                **rollout_summary,
                "mean_train_loss": (sum(train_losses) / len(train_losses) if train_losses else None),
                "step_seconds": time.monotonic() - step_started,
                "arq_positive_token_id": arq.positive_token_id,
                "arq_negative_token_id": arq.negative_token_id,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info(
                "algorithm=grpo step=%s rows=%s success=%.3f reward=%.3f "
                "invalid_tool_rate=%.3f mean_turns=%.2f loss=%s advantage=%s",
                step,
                len(trajectories),
                metrics["success_rate"],
                metrics["mean_reward"],
                metrics["invalid_tool_rate"],
                metrics["mean_turns"],
                metrics["mean_train_loss"],
                advantage_summary,
            )
            if (step + 1) % 10 == 0:
                policy.save(f"arq-grpo-checkpoint-{step + 1}")

        sync_rollout_weights()
        record_evaluation("trained", rollout(eval_prompts))

    policy.save("arq-grpo-final")


if __name__ == "__main__":
    main()
