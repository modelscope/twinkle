"""Evaluate a frozen base model and a saved LoRA policy on the fixed task set.

Both phases use the same vLLM sampler and the same CountingEnv/seed protocol as
the ARQ-PPO and GRPO runs.  This is useful when a mechanism ablation trains
with a different sampler (for example, token-level PPO uses a colocated HF
sampler because its critic needs the second device).
"""

import os
from pathlib import Path
from typing import Any

import json
from arq_ppo import (
    DEVICE_TYPE,
    ENV_NAME,
    EVAL_REPEATS,
    EVAL_SEED,
    EVAL_SIZE,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    MAX_TURNS,
    MODEL_ID,
    NEGATIVE_TOKEN,
    POSITIVE_TOKEN,
    REWARD_MAX,
    SEED,
    TEMPERATURE,
    VALUE_TEMPERATURE,
    VLLM_MEMORY_UTILIZATION,
    eval_set_digest,
    make_eval_prompts,
    make_env,
    summarize_rollouts,
)
from peft import LoraConfig

import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
from twinkle.arq import ARQConfig
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.sampler import vLLMSampler
from twinkle.template import Qwen3_5Template, Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

logger = get_logger()
ADAPTER_PATH = os.environ.get("ARQ_EVAL_ADAPTER_PATH", "")
METHOD = os.environ.get("ARQ_EVAL_METHOD", "unknown")
TRAIN_SEED = int(os.environ.get("ARQ_EVAL_TRAIN_SEED", "0"))
METRICS_PATH = os.environ.get(
    "ARQ_ALIGNED_EVAL_METRICS_PATH",
    "arq-aligned-eval-metrics.jsonl",
)


def main() -> None:
    if not ADAPTER_PATH:
        raise ValueError("ARQ_EVAL_ADAPTER_PATH must point to the saved LoRA checkpoint")

    template_name = get_template_for_model(MODEL_ID)
    template_cls = Qwen3_5Template if template_name == "Qwen3_5Template" else Template
    groups = [
        DeviceGroup(name="policy", ranks=[0], device_type=DEVICE_TYPE),
        DeviceGroup(name="sampler", ranks=[1], device_type=DEVICE_TYPE),
    ]
    policy_mesh = DeviceMesh.from_sizes(world_size=1, fsdp_size=1, dp_size=1)
    sampler_mesh = DeviceMesh.from_sizes(world_size=1, dp_size=1)
    twinkle.initialize(
        mode="ray",
        nproc_per_node=2,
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
    sampler.set_template(template_name, model_id=MODEL_ID, enable_thinking=False)
    checkpoint_manager = CheckpointEngineManager(model=policy, sampler=sampler)
    rollout = MultiTurnRollout(
        sampler=sampler,
        template=rollout_template,
        sampling_params=arq.mask_sampling_params(
            SamplingParams(
                max_tokens=MAX_NEW_TOKENS,
                num_samples=1,
                logprobs=1,
                temperature=TEMPERATURE,
                top_p=0.95,
                seed=SEED,
            )
        ),
        max_turns=MAX_TURNS,
        max_trajectory_tokens=MAX_LENGTH,
        env=make_env(),
        stop_after_stuck_turns=2,
        seed=SEED,
    )

    logger.info(get_device_placement())
    metrics_path = Path(METRICS_PATH)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    eval_prompts = make_eval_prompts(EVAL_SIZE, seed=EVAL_SEED, repeats=EVAL_REPEATS)
    value_token_ids = set(arq.value_token_ids)
    with metrics_path.open("w", encoding="utf-8") as metrics_stream:

        def evaluate(phase: str, rows: list[dict[str, Any]]) -> None:
            summary = summarize_rollouts(rows, value_token_ids)
            if summary["arq_value_token_hits"]:
                raise RuntimeError(f"ARQ value tokens leaked into aligned evaluation {phase!r}")
            metrics = {
                "event": "eval",
                "algorithm": "aligned_vllm_policy",
                "method": METHOD,
                "env_name": ENV_NAME,
                "train_seed": TRAIN_SEED,
                "phase": phase,
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                "eval_repeats": EVAL_REPEATS,
                "eval_set_digest": eval_set_digest(seed=EVAL_SEED, count=EVAL_SIZE),
                **summary,
                "adapter_path": ADAPTER_PATH,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("aligned eval phase=%s summary=%s", phase, summary)

        checkpoint_manager.sync_weights(merge_and_sync=False)
        sampler.reset_prefix_cache()
        evaluate("base", rollout(eval_prompts))

        policy.load(ADAPTER_PATH)
        checkpoint_manager.sync_weights(merge_and_sync=False)
        sampler.reset_prefix_cache()
        evaluate("trained", rollout(eval_prompts))


if __name__ == "__main__":
    main()
