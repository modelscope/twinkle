"""Track the frozen base model on the ARQ-PPO training prompt stream.

This is a sanity reference, not a training baseline.  Algorithm comparisons use
GRPO and token-level PPO, which perform their own rollout and optimizer updates.
"""

import os
import random
import time
from pathlib import Path

import json
from arq_ppo import (
    BATCH_PROMPTS,
    DEVICE_TYPE,
    ENV_NAME,
    EVAL_REPEATS,
    EVAL_SEED,
    EVAL_SIZE,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    MAX_STEPS,
    MAX_TURNS,
    MODEL_ID,
    NEGATIVE_TOKEN,
    POLICY_DEVICES,
    POSITIVE_TOKEN,
    REWARD_MAX,
    SAMPLER_BACKEND,
    SAMPLER_DEVICES,
    SEED,
    TEMPERATURE,
    VALUE_TEMPERATURE,
    VLLM_MEMORY_UTILIZATION,
    eval_set_digest,
    finalize_rollout_rewards,
    make_env,
    make_eval_prompts,
    summarize_rollouts,
)
from benchmark_env import make_prompts

import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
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
FROZEN_BASE_METRICS_PATH = os.environ.get(
    "ARQ_FROZEN_BASE_METRICS_PATH",
    os.environ.get("ARQ_BASELINE_METRICS_PATH", "arq-frozen-base-reference-metrics.jsonl"),
)
BASELINE_MODE = os.environ.get("ARQ_BASELINE_MODE", "train_stream")


class BenchmarkTransformersSampler(TransformersSampler):
    template_backend = "transformers"


def main() -> None:
    random.seed(SEED)
    if POLICY_DEVICES != 1:
        raise ValueError("frozen_base_reference.py expects one policy device")
    if SAMPLER_BACKEND == "vllm" and SAMPLER_DEVICES != 1:
        raise ValueError("vLLM frozen base expects one sampler device")
    if SAMPLER_BACKEND == "transformers" and SAMPLER_DEVICES != 0:
        raise ValueError("Transformers frozen base expects no sampler device")
    if SAMPLER_BACKEND not in {"vllm", "transformers"}:
        raise ValueError(f"unknown ARQ_SAMPLER_BACKEND: {SAMPLER_BACKEND}")

    template_name = get_template_for_model(MODEL_ID)
    template_cls = Qwen3_5Template if template_name == "Qwen3_5Template" else Template
    num_devices = POLICY_DEVICES + SAMPLER_DEVICES
    groups = [DeviceGroup(name="policy", ranks=list(range(POLICY_DEVICES)), device_type=DEVICE_TYPE)]
    if SAMPLER_BACKEND == "vllm":
        groups.append(
            DeviceGroup(
                name="sampler",
                ranks=list(range(POLICY_DEVICES, num_devices)),
                device_type=DEVICE_TYPE,
            )
        )
    policy_mesh = DeviceMesh.from_sizes(world_size=POLICY_DEVICES, fsdp_size=1, dp_size=1)
    sampler_mesh = (
        DeviceMesh.from_sizes(world_size=SAMPLER_DEVICES, dp_size=SAMPLER_DEVICES) if SAMPLER_DEVICES else None
    )
    if SAMPLER_BACKEND == "transformers" and num_devices == 1:
        twinkle.initialize(mode="local", global_device_mesh=policy_mesh)
    else:
        twinkle.initialize(mode="ray", nproc_per_node=num_devices, groups=groups, lazy_collect=False)

    policy = TransformersModel(
        model_id=MODEL_ID,
        device_mesh=policy_mesh,
        remote_group="policy",
    )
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
                "enable_lora": True,
            },
            device_mesh=sampler_mesh,
            remote_group="sampler",
        )
        sampler.set_template(template_name, model_id=MODEL_ID, enable_thinking=False)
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
    )

    logger.info(get_device_placement())
    if checkpoint_manager is not None:
        checkpoint_manager.sync_weights(merge_and_sync=False)
        sampler.reset_prefix_cache()
    value_token_ids = set(arq.value_token_ids)
    metrics_file = Path(FROZEN_BASE_METRICS_PATH)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("w", encoding="utf-8") as metrics_stream:
        if BASELINE_MODE == "fixed_eval":
            rows = rollout(make_eval_prompts(EVAL_SIZE, seed=EVAL_SEED, repeats=EVAL_REPEATS))
            rows = finalize_rollout_rewards(rows)
            summary = summarize_rollouts(rows, value_token_ids)
            metrics = {
                "event": "eval",
                "algorithm": "frozen_base_reference",
                "phase": "base",
                "env_name": ENV_NAME,
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                "eval_repeats": EVAL_REPEATS,
                "eval_set_digest": eval_set_digest(seed=EVAL_SEED, count=EVAL_SIZE),
                **summary,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("frozen base fixed eval summary=%s", summary)
            return
        if BASELINE_MODE != "train_stream":
            raise ValueError(f"unknown ARQ_BASELINE_MODE: {BASELINE_MODE}")
        for step in range(MAX_STEPS):
            started = time.monotonic()
            prompts = make_prompts(
                BATCH_PROMPTS,
                seed=SEED,
                split="train",
                offset=step * BATCH_PROMPTS,
            )
            rows = rollout(prompts)
            summary = summarize_rollouts(rows, value_token_ids)
            if summary["arq_value_token_hits"]:
                raise RuntimeError(
                    f"ARQ value tokens leaked into baseline training rollout: {summary['arq_value_token_hits']} hit(s)"
                )
            metrics = {
                "event": "train",
                "algorithm": "frozen_base_reference",
                "phase": "frozen_base_reference",
                **summary,
                "step": step,
                "step_seconds": time.monotonic() - started,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info(
                "baseline step=%s success=%s reward=%s invalid=%s turns=%s",
                step,
                summary["success_rate"],
                summary["mean_reward"],
                summary["invalid_tool_rate"],
                summary["mean_turns"],
            )


if __name__ == "__main__":
    main()
