"""Token-level PPO baseline on the shared ARQ benchmark.

This recipe is an experiment control, not a new core capability. It keeps the
task, model, LoRA layout, rollout budget, and fixed evaluation set aligned with
the ARQ-PPO candidate while replacing the shared-head V/Q critic with a standard
token-level GAE estimator and an independent full-parameter value model.

Device layout:
  rank 0: LoRA policy, with TransformersSampler generating from the same weights
  rank 1: full-parameter TransformersValueModel critic
"""

import os
import random
import time
from pathlib import Path
from typing import Any

import arq_ppo as benchmark
import json
from peft import LoraConfig

import twinkle
import torch
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
from twinkle.advantage import GAEAdvantage
from twinkle.data_format import SamplingParams
from twinkle.model import TransformersModel, TransformersValueModel
from twinkle.processor import InputProcessor
from twinkle.sampler import TransformersSampler
from twinkle.template import Qwen3_5Template, Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

logger = get_logger()


class BenchmarkTransformersSampler(TransformersSampler):
    """Declare the engine/template backend consumed by MultiTurnRollout."""

    template_backend = "transformers"


MODEL_ID = os.environ.get("ARQ_MODEL_ID", benchmark.MODEL_ID)
DEVICE_TYPE = benchmark.DEVICE_TYPE
POLICY_DEVICES = 1
CRITIC_DEVICES = 1
NUM_DEVICES = POLICY_DEVICES + CRITIC_DEVICES

BATCH_PROMPTS = benchmark.BATCH_PROMPTS
MAX_TURNS = benchmark.MAX_TURNS
MAX_NEW_TOKENS = benchmark.MAX_NEW_TOKENS
MAX_LENGTH = benchmark.MAX_LENGTH
MAX_STEPS = benchmark.MAX_STEPS
MICRO_BATCH_SIZE = benchmark.MICRO_BATCH_SIZE
MINI_BATCH_SIZE = int(os.environ.get("ARQ_TOKEN_PPO_MINI_BATCH", str(BATCH_PROMPTS)))
PPO_EPOCHS = benchmark.PPO_EPOCHS
POLICY_LR = benchmark.LEARNING_RATE
CRITIC_LR = float(os.environ.get("ARQ_TOKEN_PPO_CRITIC_LR", str(POLICY_LR)))
EVAL_SIZE = benchmark.EVAL_SIZE
EVAL_REPEATS = benchmark.EVAL_REPEATS
EVAL_SEED = benchmark.EVAL_SEED
EVAL_BASE = benchmark.EVAL_BASE
TEMPERATURE = benchmark.TEMPERATURE
SEED = benchmark.SEED
EPSILON = float(os.environ.get("ARQ_TOKEN_PPO_EPSILON", "0.2"))
VALUE_CLIP = float(os.environ.get("ARQ_TOKEN_PPO_VALUE_CLIP", "0.2"))
GAMMA = float(os.environ.get("ARQ_TOKEN_PPO_GAMMA", "1.0"))
GAE_LAMBDA = float(os.environ.get("ARQ_TOKEN_PPO_GAE_LAMBDA", "0.95"))
KL_COEF = float(os.environ.get("ARQ_TOKEN_PPO_KL_COEF", "0.0"))
GRAD_CLIP = float(os.environ.get("ARQ_TOKEN_PPO_GRAD_CLIP", "1.0"))
METRICS_PATH = os.environ.get("ARQ_TOKEN_PPO_METRICS_PATH", "arq-token-ppo-metrics.jsonl")
CHECKPOINT_PREFIX = os.environ.get("ARQ_TOKEN_PPO_CHECKPOINT_PREFIX", "arq-token-ppo")
ADAPTER_NAME = "default"


def _validate_config() -> None:
    if benchmark.POLICY_DEVICES != 1:
        raise ValueError(
            "token-level PPO baseline fixes one policy device and one critic device; "
            f"got ARQ_POLICY_DEVICES={benchmark.POLICY_DEVICES}"
        )
    if BATCH_PROMPTS <= 0 or MINI_BATCH_SIZE <= 0:
        raise ValueError("ARQ_BATCH_PROMPTS and ARQ_TOKEN_PPO_MINI_BATCH must be positive")
    if MAX_STEPS <= 0 or PPO_EPOCHS <= 0:
        raise ValueError("ARQ_MAX_STEPS and ARQ_PPO_EPOCHS must be positive")
    if not 0.0 <= GAMMA <= 1.0 or not 0.0 <= GAE_LAMBDA <= 1.0:
        raise ValueError("gamma and GAE lambda must be in [0, 1]")
    if KL_COEF < 0:
        raise ValueError("ARQ_TOKEN_PPO_KL_COEF must be non-negative")


def _episode_reward_rows(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold each episode outcome into one ORM column for terminal GAE."""
    rows = []
    for trajectory in trajectories:
        env_reward = (trajectory.get("rewards") or {}).get("env")
        reward = float(env_reward) if env_reward is not None else float(sum(trajectory.get("arq_turn_rewards") or ()))
        rows.append({"rewards": {"orm": {"episode_reward": reward}}})
    return rows


def _loss_value(outputs: Any) -> float | None:
    if outputs is None:
        return None
    loss = outputs.get("loss")
    if loss is None:
        return None
    return float(loss.detach().cpu() if hasattr(loss, "detach") else loss)


def main() -> None:
    _validate_config()
    random.seed(SEED)
    torch.manual_seed(SEED)
    benchmark.assert_split_disjoint(
        train_seed=SEED,
        eval_seed=EVAL_SEED,
        train_count=MAX_STEPS,
        eval_count=EVAL_SIZE,
    )

    template_name = get_template_for_model(MODEL_ID)
    template_cls = Qwen3_5Template if template_name == "Qwen3_5Template" else Template
    groups = [
        DeviceGroup(name="policy", ranks=[0], device_type=DEVICE_TYPE),
        DeviceGroup(name="critic", ranks=[1], device_type=DEVICE_TYPE),
    ]
    policy_mesh = DeviceMesh.from_sizes(world_size=POLICY_DEVICES, fsdp_size=1, dp_size=1)
    critic_mesh = DeviceMesh.from_sizes(world_size=CRITIC_DEVICES, fsdp_size=1, dp_size=1)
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
        ADAPTER_NAME,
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
    policy.set_optimizer("AdamW", lr=POLICY_LR)
    policy.set_lr_scheduler(
        "CosineAnnealingLR",
        T_max=MAX_STEPS,
        eta_min=0,
    )
    policy.set_loss(
        "PPOLoss",
        epsilon=EPSILON,
        entropy_coef=0.0,
        loss_agg_mode="token-mean",
    )
    policy.set_processor(InputProcessor, padding_free=False)
    policy.set_template(
        template_name,
        model_id=MODEL_ID,
        enable_thinking=False,
        max_length=MAX_LENGTH,
    )

    critic = TransformersValueModel(
        model_id=MODEL_ID,
        device_mesh=critic_mesh,
        remote_group="critic",
    )
    critic.set_optimizer("AdamW", lr=CRITIC_LR)
    critic.set_lr_scheduler(
        "CosineAnnealingLR",
        T_max=MAX_STEPS,
        eta_min=0,
    )
    critic.set_loss(
        "PPOValueLoss",
        cliprange_value=VALUE_CLIP,
        vf_coef=1.0,
    )
    critic.set_processor(InputProcessor, padding_free=False)
    critic.set_template(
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
    sampler = BenchmarkTransformersSampler(model=policy, template=rollout_template)
    sampling_params = SamplingParams(
        max_tokens=MAX_NEW_TOKENS,
        num_samples=1,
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
        env=benchmark.make_env(),
        stop_after_stuck_turns=2,
        seed=SEED,
        concurrency=1,
    )
    advantage = GAEAdvantage(
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        normalize=True,
        kl_coef=KL_COEF,
        kl_kind="k1",
        # The episode reward is handed in as the ORM column below. Disable the
        # trajectory-owned env column so the same reward is not folded twice.
        env_reward_weight=0.0,
    )

    logger.info(get_device_placement())
    metrics_file = Path(METRICS_PATH)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("w", encoding="utf-8") as metrics_stream:

        def record_evaluation(label: str, rows: list[dict[str, Any]]) -> None:
            rows = benchmark.finalize_rollout_rewards(rows)
            summary = benchmark.summarize_rollouts(rows, set())
            metrics = {
                "event": "eval",
                "algorithm": "token_ppo",
                "phase": label,
                "env_name": benchmark.ENV_NAME,
                "train_seed": SEED,
                "sampler_backend": "transformers",
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                "eval_repeats": EVAL_REPEATS,
                "eval_set_digest": benchmark.eval_set_digest(seed=EVAL_SEED, count=EVAL_SIZE),
                **summary,
                "kl_coef": KL_COEF,
                "reference": "policy.forward_only(disable_lora=True)",
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("eval phase=%s summary=%s", label, summary)

        eval_prompts = benchmark.make_eval_prompts(EVAL_SIZE, seed=EVAL_SEED, repeats=EVAL_REPEATS)
        if EVAL_BASE:
            record_evaluation("base", rollout(eval_prompts))

        for step in range(MAX_STEPS):
            step_started = time.monotonic()
            prompts = benchmark.make_sampled_prompts(
                step,
                sample_count=BATCH_PROMPTS,
                seed=SEED,
                split="train",
            )
            rollout_rows = rollout(prompts)
            if not rollout_rows:
                raise RuntimeError(f"token-level PPO step {step} produced no trajectories")
            rollout_rows = benchmark.finalize_rollout_rewards(rollout_rows)

            summary = benchmark.summarize_rollouts(rollout_rows, set())
            trajectories = [row for row in rollout_rows if row.get("response_token_ids") and row.get("rollout_logps")]
            if not trajectories:
                raise RuntimeError(f"token-level PPO step {step} produced no trainable trajectories")

            # The sampler's rollout_logps are the old-policy lane. GAEAdvantage
            # reads and writes them onto the trajectories for PPOLoss.
            reference = policy.forward_only(
                inputs=trajectories,
                output_frame="response",
                output_fields=("logps",),
                disable_lora=True,
                temperature=TEMPERATURE,
            )
            critic_out = critic.forward_only(
                inputs=trajectories,
                output_frame="response",
                output_fields=("values",),
            )
            trajectories, advantage_summary = advantage(
                trajectories,
                scores=_episode_reward_rows(trajectories),
                ref_out=reference,
                value_out=critic_out,
            )

            policy_losses = []
            critic_losses = []
            optimizer_steps = 0
            indices = list(range(len(trajectories)))
            for _ in range(PPO_EPOCHS):
                random.shuffle(indices)
                for start in range(0, len(indices), MINI_BATCH_SIZE):
                    chosen = indices[start : start + MINI_BATCH_SIZE]
                    mini_batch = [trajectories[index] for index in chosen]
                    old_logps = [trajectories[index]["old_logps"] for index in chosen]
                    old_values = [trajectories[index]["old_values"] for index in chosen]
                    returns = [trajectories[index]["returns"] for index in chosen]
                    advantages = [trajectories[index]["advantages"] for index in chosen]

                    policy_outputs = policy.forward_backward(
                        inputs=mini_batch,
                        old_logps=old_logps,
                        advantages=advantages,
                        micro_batch_size=MICRO_BATCH_SIZE,
                        temperature=TEMPERATURE,
                    )
                    policy.clip_grad_and_step(max_grad_norm=GRAD_CLIP)
                    policy_loss = _loss_value(policy_outputs)
                    if policy_loss is not None:
                        policy_losses.append(policy_loss)

                    critic_outputs = critic.forward_backward(
                        inputs=mini_batch,
                        old_values=old_values,
                        returns=returns,
                        advantages=advantages,
                        micro_batch_size=MICRO_BATCH_SIZE,
                    )
                    critic.clip_grad_and_step(max_grad_norm=GRAD_CLIP)
                    critic_loss = _loss_value(critic_outputs)
                    if critic_loss is not None:
                        critic_losses.append(critic_loss)
                    optimizer_steps += 1

            metrics = {
                **advantage_summary,
                **summary,
                "event": "train",
                "algorithm": "token_ppo",
                "env_name": benchmark.ENV_NAME,
                "train_seed": SEED,
                "sampler_backend": "transformers",
                "step": step,
                "unique_train_prompts": 1,
                "rollout_rows": len(rollout_rows),
                "rows": len(trajectories),
                "optimizer_steps": optimizer_steps,
                "ppo_epochs": PPO_EPOCHS,
                "mini_batch_size": MINI_BATCH_SIZE,
                "mean_policy_loss": (sum(policy_losses) / len(policy_losses) if policy_losses else None),
                "mean_critic_loss": (sum(critic_losses) / len(critic_losses) if critic_losses else None),
                "kl_coef": KL_COEF,
                "reference": "policy.forward_only(disable_lora=True)",
                "critic_model": "TransformersValueModel(full-parameter)",
                "step_seconds": time.monotonic() - step_started,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info(
                "step=%s rows=%s success=%.3f reward=%.3f turns=%.2f policy_loss=%s critic_loss=%s",
                step,
                metrics["rows"],
                metrics["success_rate"],
                metrics["mean_reward"],
                metrics["mean_turns"],
                metrics["mean_policy_loss"],
                metrics["mean_critic_loss"],
            )
            if (step + 1) % 10 == 0:
                policy.save(f"{CHECKPOINT_PREFIX}-policy-{step + 1}")
                critic.save(f"{CHECKPOINT_PREFIX}-critic-{step + 1}")

        record_evaluation("trained", rollout(eval_prompts))

    policy.save(f"{CHECKPOINT_PREFIX}-policy-final")
    critic.save(f"{CHECKPOINT_PREFIX}-critic-final")


if __name__ == "__main__":
    main()
