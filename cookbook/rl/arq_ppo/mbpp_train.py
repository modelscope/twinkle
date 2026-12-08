"""Fair ARQ/GRPO/token-PPO training on the official MBPP multi-turn code task."""

import os
import random
import time
from pathlib import Path
from typing import Any

import json
import torch

try:
    from mbpp_benchmark import (
        ENV_NAME,
        MAX_TURNS,
        REWARD_MAX,
        assert_split_disjoint,
        eval_set_digest,
        finalize_rollout_rewards,
        make_env,
        make_eval_prompts,
        make_sampled_prompts,
        score_episode_end,
        summarize_rollouts,
    )
except ModuleNotFoundError as error:
    if error.name != "mbpp_benchmark":
        raise
    from cookbook.rl.arq_ppo.mbpp_benchmark import (
        ENV_NAME,
        MAX_TURNS,
        REWARD_MAX,
        assert_split_disjoint,
        eval_set_digest,
        finalize_rollout_rewards,
        make_env,
        make_eval_prompts,
        make_sampled_prompts,
        score_episode_end,
        summarize_rollouts,
    )
from peft import LoraConfig

try:
    from mbpp_calibration import collect_calibration
except ModuleNotFoundError as error:
    if error.name != "mbpp_calibration":
        raise
    from cookbook.rl.arq_ppo.mbpp_calibration import collect_calibration

import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
from twinkle.advantage import GAEAdvantage, GRPOAdvantage
from twinkle.arq_ppo import ARQPPOTrainer
from twinkle.data_format import SamplingParams
from twinkle.model import TransformersModel, TransformersValueModel
from twinkle.processor import InputProcessor
from twinkle.sampler import TransformersSampler
from twinkle.template import Qwen3_5Template, Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

logger = get_logger()

ALGORITHM = os.environ.get("ARQ_ALGORITHM", "arq")
MODEL_ID = os.environ.get("ARQ_MODEL_ID", "ms://Qwen/Qwen3-0.6B")
DEVICE_TYPE = os.environ.get("ARQ_DEVICE_TYPE", "NPU")
SEED = int(os.environ.get("ARQ_SEED", "20261207"))
MAX_STEPS = int(os.environ.get("ARQ_MAX_STEPS", "100"))
GROUP_SIZE = int(os.environ.get("ARQ_BATCH_PROMPTS", "4"))
ROLLOUTS_PER_TASK = int(os.environ.get("ARQ_ROLLOUTS_PER_TASK", "1" if ALGORITHM == "arq" else str(GROUP_SIZE)))
MAX_NEW_TOKENS = int(os.environ.get("ARQ_MAX_NEW_TOKENS", "512"))
MAX_LENGTH = int(os.environ.get("ARQ_MAX_LENGTH", "4096"))
MICRO_BATCH_SIZE = int(os.environ.get("ARQ_MICRO_BATCH_SIZE", "1"))
PPO_EPOCHS = int(os.environ.get("ARQ_PPO_EPOCHS", "2"))
LEARNING_RATE = float(os.environ.get("ARQ_LEARNING_RATE", "1e-5"))
TEMPERATURE = float(os.environ.get("ARQ_TEMPERATURE", "0.8"))
EVAL_SIZE = int(os.environ.get("ARQ_EVAL_SIZE", "64"))
EVAL_SEED = int(os.environ.get("ARQ_EVAL_SEED", "99102026"))
EVAL_REPEATS = int(os.environ.get("ARQ_EVAL_REPEATS", "1"))
EVAL_BASE = os.environ.get("ARQ_EVAL_BASE", "0").lower() not in {"0", "false", "no"}
CALIBRATION_SIZE = int(os.environ.get("ARQ_CALIBRATION_SIZE", "0"))
CALIBRATION_BRANCHES = int(os.environ.get("ARQ_CALIBRATION_BRANCHES", "3"))
CALIBRATION_SEED = int(os.environ.get("ARQ_CALIBRATION_SEED", "77102026"))
CALIBRATION_PATH = os.environ.get("ARQ_CALIBRATION_PATH", f"mbpp-{ALGORITHM}-calibration.json")
SAVE_STEPS = int(os.environ.get("ARQ_SAVE_STEPS", "10"))
SAVE_FINAL = os.environ.get("ARQ_SAVE_FINAL", "1").lower() not in {"0", "false", "no"}
METRICS_PATH = os.environ.get("ARQ_MBPP_METRICS_PATH", f"mbpp-{ALGORITHM}-metrics.jsonl")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ARQ_VARIANT = os.environ.get("ARQ_VARIANT", "baseline")
ARQ_VARIANT_CONFIG = {
    "baseline": {},
    "q_v": {"policy_advantage": "q_minus_v"},
}


class BenchmarkTransformersSampler(TransformersSampler):
    template_backend = "transformers"


def _loss_value(outputs: Any) -> float | None:
    if outputs is None:
        return None
    loss = outputs.get("loss")
    if loss is None:
        return None
    return float(loss.detach().cpu() if hasattr(loss, "detach") else loss)


def _process_hbm_metrics() -> dict[str, int]:
    if DEVICE_TYPE != "NPU" or not hasattr(torch, "npu"):
        return {}
    try:
        return {
            "process_hbm_allocated_bytes": int(torch.npu.memory_allocated()),
            "process_hbm_peak_bytes": int(torch.npu.max_memory_allocated()),
        }
    except (RuntimeError, AttributeError):
        return {}


def _episode_reward_rows(rows):
    return [{"rewards": {"orm": {"episode_reward": float((row.get("rewards") or {}).get("env", 0.0))}}} for row in rows]


def _trainable_rows(rows):
    return [row for row in rows if row.get("response_token_ids") and row.get("rollout_logps")]


def _prepare_grpo_rows(rollout_rows, advantage):
    """Score complete groups and reject episodes that cannot participate in training."""
    rows, summary = advantage(list(rollout_rows))
    trainable = _trainable_rows(rows)
    if len(trainable) != len(rows):
        raise RuntimeError("GRPO group contains an untrainable episode; regenerate it instead of changing group size")
    return trainable, summary


def _validate_config() -> None:
    if ALGORITHM not in {"arq", "grpo", "token_ppo", "base"}:
        raise ValueError(f"unknown ARQ_ALGORITHM: {ALGORITHM!r}")
    if ARQ_VARIANT not in ARQ_VARIANT_CONFIG:
        raise ValueError(f"unknown ARQ_VARIANT: {ARQ_VARIANT!r}")
    if GROUP_SIZE != 4:
        raise ValueError("the controlled comparison fixes four rollouts per task")
    if ROLLOUTS_PER_TASK < 1 or (ALGORITHM == "grpo" and ROLLOUTS_PER_TASK != GROUP_SIZE):
        raise ValueError("only ARQ and token-PPO may change rollouts per task; GRPO uses four")
    if min(MAX_STEPS, GROUP_SIZE, MAX_NEW_TOKENS, MAX_LENGTH, MICRO_BATCH_SIZE, PPO_EPOCHS) <= 0:
        raise ValueError("steps, group size, token limits, micro-batch, and PPO epochs must be positive")
    if CALIBRATION_SIZE and ALGORITHM != "arq":
        raise ValueError("Q/V calibration is only defined for ARQ")
    if CALIBRATION_SIZE < 0 or CALIBRATION_SIZE > 90 or (CALIBRATION_SIZE and CALIBRATION_BRANCHES < 2):
        raise ValueError("calibration requires 0-90 validation states and at least two branches")


def main() -> None:
    _validate_config()
    random.seed(SEED)
    torch.manual_seed(SEED)
    assert_split_disjoint(
        train_seed=SEED,
        eval_seed=EVAL_SEED,
        train_count=MAX_STEPS,
        eval_count=EVAL_SIZE,
    )
    is_token_ppo = ALGORITHM == "token_ppo"
    policy_mesh = DeviceMesh.from_sizes(world_size=1, fsdp_size=1, dp_size=1)
    if is_token_ppo:
        groups = [
            DeviceGroup(name="policy", ranks=[0], device_type=DEVICE_TYPE),
            DeviceGroup(name="critic", ranks=[1], device_type=DEVICE_TYPE),
        ]
        twinkle.initialize(mode="ray", nproc_per_node=2, groups=groups, lazy_collect=False)
    else:
        twinkle.initialize(mode="local", global_device_mesh=policy_mesh)

    template_name = get_template_for_model(MODEL_ID)
    template_cls = Qwen3_5Template if template_name == "Qwen3_5Template" else Template
    rollout_template = template_cls(MODEL_ID, max_length=MAX_LENGTH, enable_thinking=False)
    rollout_template.truncation_strategy = "delete"
    policy = TransformersModel(model_id=MODEL_ID, device_mesh=policy_mesh, remote_group="policy")

    arq = None
    if ALGORITHM == "arq":
        arq = ARQPPOTrainer.attach(
            policy,
            rollout_template.tokenizer,
            positive_token="<|vision_start|>",
            negative_token="<|vision_end|>",
            value_temperature=REWARD_MAX,
            reward_max=REWARD_MAX,
            lora_targets=LORA_TARGETS,
            lora_kwargs={"r": 8, "lora_alpha": 16, "lora_dropout": 0.05},
            **ARQ_VARIANT_CONFIG[ARQ_VARIANT],
        )
    elif ALGORITHM != "base":
        policy.add_adapter_to_model(
            "default",
            LoraConfig(
                target_modules=LORA_TARGETS,
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                modules_to_save=["lm_head"],
            ),
        )
    if ALGORITHM != "base":
        policy.set_optimizer("AdamW", lr=LEARNING_RATE)
        policy.set_lr_scheduler("CosineAnnealingLR", T_max=MAX_STEPS, eta_min=0)
        if ALGORITHM == "grpo":
            policy.set_loss("GRPOLoss", epsilon=0.2)
        elif is_token_ppo:
            policy.set_loss("PPOLoss", epsilon=0.2, entropy_coef=0.0, loss_agg_mode="token-mean")
    if arq is None:
        policy.set_processor(InputProcessor, padding_free=False)
    policy.set_template(template_name, model_id=MODEL_ID, enable_thinking=False, max_length=MAX_LENGTH)

    critic = None
    if is_token_ppo:
        critic = TransformersValueModel(
            model_id=MODEL_ID,
            device_mesh=policy_mesh,
            remote_group="critic",
        )
        critic.set_optimizer("AdamW", lr=LEARNING_RATE)
        critic.set_lr_scheduler("CosineAnnealingLR", T_max=MAX_STEPS, eta_min=0)
        critic.set_loss("PPOValueLoss", cliprange_value=0.2, vf_coef=1.0)
        critic.set_processor(InputProcessor, padding_free=False)
        critic.set_template(template_name, model_id=MODEL_ID, enable_thinking=False, max_length=MAX_LENGTH)

    sampler = BenchmarkTransformersSampler(model=policy, template=rollout_template)
    sampling_params = SamplingParams(
        max_tokens=MAX_NEW_TOKENS,
        num_samples=1,
        logprobs=1,
        temperature=TEMPERATURE,
        top_p=0.95,
        seed=SEED,
    )
    if arq is not None:
        sampling_params = arq.mask_sampling_params(sampling_params)
    rollout = MultiTurnRollout(
        sampler=sampler,
        template=rollout_template,
        sampling_params=sampling_params,
        max_turns=MAX_TURNS,
        max_trajectory_tokens=MAX_LENGTH,
        env=make_env(),
        on_episode_end=score_episode_end,
        stop_after_stuck_turns=2,
        seed=SEED,
        concurrency=1,
    )
    value_token_ids = set(arq.value_token_ids) if arq is not None else set()
    grpo_advantage = GRPOAdvantage(num_generations=GROUP_SIZE, scale_rewards="group")
    ppo_advantage = GAEAdvantage(
        gamma=1.0,
        gae_lambda=0.95,
        normalize=True,
        kl_coef=0.0,
        kl_kind="k1",
        env_reward_weight=0.0,
    )

    logger.info(get_device_placement())
    metrics_path = Path(METRICS_PATH)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as metrics_stream:

        def record_evaluation(phase: str, rows: list[dict[str, Any]]) -> None:
            rows = finalize_rollout_rewards(rows)
            summary = summarize_rollouts(rows, value_token_ids)
            if summary["arq_value_token_hits"]:
                raise RuntimeError("ARQ value tokens leaked into MBPP rollout output")
            metrics = {
                "event": "eval",
                "algorithm": "frozen_base_reference" if ALGORITHM == "base" else ALGORITHM,
                "phase": phase,
                "env_name": ENV_NAME,
                "train_seed": SEED,
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                "eval_repeats": EVAL_REPEATS,
                "eval_set_digest": eval_set_digest(seed=EVAL_SEED, count=EVAL_SIZE),
                **summary,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("eval phase=%s summary=%s", phase, summary)

        eval_prompts = make_eval_prompts(EVAL_SIZE, seed=EVAL_SEED, repeats=EVAL_REPEATS)
        if ALGORITHM == "base":
            record_evaluation("base", rollout(eval_prompts))
            return
        if EVAL_BASE:
            record_evaluation("base", rollout(eval_prompts))

        for step in range(MAX_STEPS):
            started = time.monotonic()
            prompts = make_sampled_prompts(step, sample_count=ROLLOUTS_PER_TASK, seed=SEED)
            rollout_rows = finalize_rollout_rewards(rollout(prompts))
            rollout_summary = summarize_rollouts(rollout_rows, value_token_ids)
            rollout_finished = time.monotonic()
            rows = list(rollout_rows) if ALGORITHM == "grpo" else _trainable_rows(rollout_rows)
            if not rows:
                raise RuntimeError(f"MBPP step {step} produced no trainable trajectories")

            policy_losses = []
            critic_losses = []
            if ALGORITHM == "arq":
                update = arq.train_batch(
                    policy,
                    rows,
                    epochs=PPO_EPOCHS,
                    micro_batch_size=MICRO_BATCH_SIZE,
                    temperature=TEMPERATURE,
                    shuffle=True,
                    seed=SEED + step,
                )
                advantage_summary = update.advantage_summary
                policy_losses = update.losses
                optimizer_steps = update.optimizer_steps
                component_losses = {}
                for components in update.loss_components:
                    for name, value in components.items():
                        component_losses.setdefault(name, []).append(value)
            elif ALGORITHM == "grpo":
                rows, advantage_summary = _prepare_grpo_rows(rows, grpo_advantage)
                if not rows:
                    raise RuntimeError(f"MBPP step {step} produced no trainable GRPO trajectories")
                old_logps = [row["old_logps"] for row in rows]
                advantages = [row["advantages"] for row in rows]
                optimizer_steps = 0
                rng = random.Random(SEED + step)
                for _ in range(PPO_EPOCHS):
                    order = list(range(len(rows)))
                    rng.shuffle(order)
                    for start in range(0, len(order), GROUP_SIZE):
                        selected = order[start : start + GROUP_SIZE]
                        outputs = policy.forward_backward(
                            inputs=[rows[index] for index in selected],
                            old_logps=[old_logps[index] for index in selected],
                            advantages=[advantages[index] for index in selected],
                            micro_batch_size=MICRO_BATCH_SIZE,
                            temperature=TEMPERATURE,
                        )
                        policy.clip_grad_and_step()
                        optimizer_steps += 1
                        loss = _loss_value(outputs)
                        if loss is not None:
                            policy_losses.append(loss)
            else:
                reference = policy.forward_only(
                    inputs=rows,
                    output_frame="response",
                    output_fields=("logps",),
                    disable_lora=True,
                    temperature=TEMPERATURE,
                )
                critic_out = critic.forward_only(inputs=rows, output_frame="response", output_fields=("values",))
                rows, advantage_summary = ppo_advantage(
                    rows,
                    scores=_episode_reward_rows(rows),
                    ref_out=reference,
                    value_out=critic_out,
                )
                optimizer_steps = 0
                rng = random.Random(SEED + step)
                for _ in range(PPO_EPOCHS):
                    order = list(range(len(rows)))
                    rng.shuffle(order)
                    for start in range(0, len(order), GROUP_SIZE):
                        selected = order[start : start + GROUP_SIZE]
                        batch = [rows[index] for index in selected]
                        policy_outputs = policy.forward_backward(
                            inputs=batch,
                            old_logps=[row["old_logps"] for row in batch],
                            advantages=[row["advantages"] for row in batch],
                            micro_batch_size=MICRO_BATCH_SIZE,
                            temperature=TEMPERATURE,
                        )
                        policy.clip_grad_and_step()
                        loss = _loss_value(policy_outputs)
                        if loss is not None:
                            policy_losses.append(loss)
                        critic_outputs = critic.forward_backward(
                            inputs=batch,
                            old_values=[row["old_values"] for row in batch],
                            returns=[row["returns"] for row in batch],
                            advantages=[row["advantages"] for row in batch],
                            micro_batch_size=MICRO_BATCH_SIZE,
                        )
                        critic.clip_grad_and_step()
                        loss = _loss_value(critic_outputs)
                        if loss is not None:
                            critic_losses.append(loss)
                        optimizer_steps += 1

            metrics = {
                **advantage_summary,
                **rollout_summary,
                "event": "train",
                "algorithm": ALGORITHM,
                "env_name": ENV_NAME,
                "train_seed": SEED,
                "step": step,
                "unique_train_prompts": 1,
                "group_size": ROLLOUTS_PER_TASK,
                "rollout_rows": len(rollout_rows),
                "rows": len(rows),
                "optimizer_steps": optimizer_steps,
                "ppo_epochs": PPO_EPOCHS,
                "mean_train_loss": sum(policy_losses) / len(policy_losses) if policy_losses else None,
                "mean_critic_loss": sum(critic_losses) / len(critic_losses) if critic_losses else None,
                "arq_variant": ARQ_VARIANT if ALGORITHM == "arq" else None,
                "loss_components": {
                    name: sum(values) / len(values)
                    for name, values in (component_losses if ALGORITHM == "arq" else {}).items()
                },
                "step_seconds": time.monotonic() - started,
                "rollout_seconds": rollout_finished - started,
                "update_seconds": time.monotonic() - rollout_finished,
                **_process_hbm_metrics(),
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info(
                "algorithm=%s step=%s success=%.3f pass_rate=%.3f reward=%.3f turns=%.2f",
                ALGORITHM,
                step,
                metrics["success_rate"],
                metrics["test_pass_rate"],
                metrics["mean_reward"],
                metrics["mean_turns"],
            )
            if SAVE_STEPS and (step + 1) % SAVE_STEPS == 0:
                policy.save(f"mbpp-{ALGORITHM}-checkpoint-{step + 1}")
                if critic is not None:
                    critic.save(f"mbpp-{ALGORITHM}-critic-checkpoint-{step + 1}")

        record_evaluation("trained", rollout(eval_prompts))
        if CALIBRATION_SIZE:
            calibration = collect_calibration(
                policy,
                rollout,
                arq,
                states=CALIBRATION_SIZE,
                branches=CALIBRATION_BRANCHES,
                seed=CALIBRATION_SEED,
            )
            calibration_path = Path(CALIBRATION_PATH)
            calibration_path.parent.mkdir(parents=True, exist_ok=True)
            calibration_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
            metrics_stream.write(
                json.dumps(
                    {
                        "event": "calibration",
                        "algorithm": ALGORITHM,
                        "train_seed": SEED,
                        **calibration["summary"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            metrics_stream.flush()
            logger.info("calibration summary=%s", calibration["summary"])

    if SAVE_FINAL:
        policy.save(f"mbpp-{ALGORITHM}-final")
        if critic is not None:
            critic.save(f"mbpp-{ALGORITHM}-critic-final")


if __name__ == "__main__":
    main()
