"""Single-rollout ARQ-PPO training on a lightweight multi-turn tool task.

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
from peft import LoraConfig

import twinkle
from twinkle import DeviceGroup, DeviceMesh, get_device_placement, get_logger
from twinkle.advantage import ARQPPOAdvantage
from twinkle.arq import ARQConfig
from twinkle.checkpoint_engine import CheckpointEngineManager
from twinkle.data_format import SamplingParams, pack_user_data, user_data_get
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.sampler import TransformersSampler, vLLMSampler
from twinkle.template import Qwen3_5Template, Template
from twinkle.template.mapping import get_template_for_model
from twinkle_agentic.envs.base import Env, StepResult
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
MAX_TURNS = int(os.environ.get("ARQ_MAX_TURNS", "8"))
MAX_NEW_TOKENS = int(os.environ.get("ARQ_MAX_NEW_TOKENS", "96"))
MAX_LENGTH = int(os.environ.get("ARQ_MAX_LENGTH", "2048"))
MAX_STEPS = int(os.environ.get("ARQ_MAX_STEPS", "50"))
MICRO_BATCH_SIZE = int(os.environ.get("ARQ_MICRO_BATCH_SIZE", "1"))
PPO_EPOCHS = int(os.environ.get("ARQ_PPO_EPOCHS", "2"))
LEARNING_RATE = float(os.environ.get("ARQ_LEARNING_RATE", "1e-5"))
EVAL_SIZE = int(os.environ.get("ARQ_EVAL_SIZE", "8"))
EVAL_SEED = int(os.environ.get("ARQ_EVAL_SEED", "20261206"))
VLLM_MEMORY_UTILIZATION = float(os.environ.get("ARQ_VLLM_MEMORY_UTILIZATION", "0.65"))

TEMPERATURE = float(os.environ.get("ARQ_TEMPERATURE", "0.8"))
VALUE_TEMPERATURE = float(os.environ.get("ARQ_VALUE_TEMPERATURE", "1.0"))
REWARD_MAX = float(os.environ.get("ARQ_REWARD_MAX", "2.0"))
SEED = int(os.environ.get("ARQ_SEED", "42"))
METRICS_PATH = os.environ.get("ARQ_METRICS_PATH", "arq-ppo-metrics.jsonl")
ADAPTER_NAME = "default"

POSITIVE_TOKEN = os.environ.get("ARQ_POSITIVE_TOKEN", "<|vision_start|>")
NEGATIVE_TOKEN = os.environ.get("ARQ_NEGATIVE_TOKEN", "<|vision_end|>")

MIN_DISTANCE = 6
MAX_DISTANCE = 10
MIN_DELTA = -2
MAX_DELTA = 2


class CountingEnv(Env):
    """A bounded-action arithmetic environment that needs several tool turns."""

    def _open(self, trajectory):
        start = int(user_data_get((trajectory or {}).get("user_data"), "start", 0))
        target = int(user_data_get((trajectory or {}).get("user_data"), "target", 0))
        state = {"value": start, "target": target, "steps": 0}
        return state, StepResult(observation=f"current={start}, target={target}")

    def _step(self, state, tool_name, arguments):
        state["steps"] += 1
        if tool_name != "adjust":
            done = state["steps"] >= MAX_TURNS - 1
            return StepResult(
                observation=f"unknown tool: {tool_name}; use adjust",
                reward=-0.3,
                done=done,
            )
        try:
            delta = int(arguments.get("delta", 0))
        except (TypeError, ValueError):
            delta = 0
        if not MIN_DELTA <= delta <= MAX_DELTA:
            done = state["steps"] >= MAX_TURNS - 1
            return StepResult(
                observation=f"invalid delta: use an integer in [{MIN_DELTA}, {MAX_DELTA}]",
                reward=-0.3,
                done=done,
            )
        state["value"] += delta
        solved = state["value"] == state["target"]
        exhausted = state["steps"] >= MAX_TURNS - 1
        reward = -0.1 if not solved else REWARD_MAX - 0.1
        if exhausted and not solved:
            reward -= 1.0
        done = solved or exhausted
        suffix = " solved" if solved else ""
        return StepResult(
            observation=f"current={state['value']}, target={state['target']}{suffix}",
            reward=reward,
            done=done,
        )

    def tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "adjust",
                    "description": (f"Add an integer delta in [{MIN_DELTA}, {MAX_DELTA}] to the current value."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "delta": {
                                "type": "integer",
                                "minimum": MIN_DELTA,
                                "maximum": MAX_DELTA,
                                "description": "Integer amount to add.",
                            },
                        },
                        "required": ["delta"],
                    },
                },
            }
        ]


SYSTEM_PROMPT = (
    "You solve arithmetic tasks with the `adjust` tool. "
    "Each call accepts an integer delta from -2 to 2. "
    "Keep calling the tool until current equals target, then stop."
)


def make_prompts(
    batch_size: int,
    *,
    seed: int,
    split: str,
    offset: int = 0,
) -> list[dict[str, Any]]:
    prompts = []
    for index in range(batch_size):
        task_index = offset + index
        rng = random.Random(seed * 1_000_003 + task_index)
        start = rng.randint(-12, 12)
        distance = rng.randint(MIN_DISTANCE, MAX_DISTANCE)
        direction = rng.choice((-1, 1))
        target = start + direction * distance
        episode_id = f"{split}-{seed}-{task_index:06d}"
        prompts.append(
            {
                "episode_id": episode_id,
                "group_key": index,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"start={start}, target={target}, distance={distance}. "
                            f"Each adjust call must use delta in [{MIN_DELTA}, {MAX_DELTA}]. "
                            "Use multiple calls to reach the target."
                        ),
                    },
                ],
                "user_data": pack_user_data({"start": start, "target": target}),
            }
        )
    return prompts


def _tool_arguments_valid(arguments: Any) -> bool:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return False
    if not isinstance(arguments, dict):
        return False
    try:
        delta = int(arguments.get("delta"))
    except (TypeError, ValueError):
        return False
    return MIN_DELTA <= delta <= MAX_DELTA


def summarize_rollouts(rows: list[dict[str, Any]], value_token_ids: set[int]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("rollout produced no trajectories")

    solved = []
    tool_calls = 0
    invalid_tool_calls = 0
    value_token_hits = 0
    rewards = []
    turns = []
    for row in rows:
        row_solved = False
        for message in row.get("messages") or ():
            content = message.get("content")
            if isinstance(content, str) and " solved" in content:
                row_solved = True
            for call in message.get("tool_calls") or ():
                tool_calls += 1
                function = call.get("function") or {}
                if function.get("name") != "adjust" or not _tool_arguments_valid(function.get("arguments")):
                    invalid_tool_calls += 1
        solved.append(row_solved)
        value_token_hits += sum(token_id in value_token_ids for token_id in row.get("response_token_ids", ()))
        rewards.append(sum(row.get("arq_turn_rewards") or ()))
        turns.append(len(row.get("arq_turn_rewards") or ()))

    return {
        "rows": len(rows),
        "success_rate": sum(solved) / len(solved),
        "mean_reward": sum(rewards) / len(rewards),
        "mean_turns": sum(turns) / len(turns),
        "tool_calls": tool_calls,
        "invalid_tool_rate": invalid_tool_calls / tool_calls if tool_calls else 0.0,
        "arq_value_token_hits": value_token_hits,
    }


def main() -> None:
    random.seed(SEED)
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
    policy.set_optimizer("AdamW", lr=LEARNING_RATE)
    policy.set_lr_scheduler("CosineAnnealingLR", T_max=MAX_STEPS, eta_min=0)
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
    policy.set_loss(
        "ARQPPOLoss",
        positive_token_id=arq.positive_token_id,
        negative_token_id=arq.negative_token_id,
        epsilon=0.2,
        cliprange_value=0.2,
        vf_coef=1.0,
        q_loss_coef=1.0,
        value_temperature=arq.value_temperature,
        reward_max=arq.reward_max,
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
        sampler.set_template(template_name, model_id=MODEL_ID, enable_thinking=False)
        checkpoint_manager = CheckpointEngineManager(model=policy, sampler=sampler)
    elif SAMPLER_BACKEND == "transformers":
        sampler = TransformersSampler(model=policy, template=rollout_template)
        checkpoint_manager = None
    else:
        raise ValueError(f"unknown ARQ_SAMPLER_BACKEND: {SAMPLER_BACKEND}")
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
        env=CountingEnv(),
        stop_after_stuck_turns=2,
        seed=SEED,
    )
    advantage = ARQPPOAdvantage(
        gamma=1.0,
        gae_lambda=0.95,
        normalize=True,
        reward_max=arq.reward_max,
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
            summary = summarize_rollouts(rows, value_token_ids)
            if summary["arq_value_token_hits"]:
                raise RuntimeError(
                    f"ARQ value tokens leaked into {label} rollout output: {summary['arq_value_token_hits']} hit(s)"
                )
            metrics = {
                "event": "eval",
                "algorithm": "arq_ppo",
                "phase": label,
                "eval_seed": EVAL_SEED,
                "eval_size": EVAL_SIZE,
                **summary,
                "arq_positive_token_id": arq.positive_token_id,
                "arq_negative_token_id": arq.negative_token_id,
            }
            metrics_stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            metrics_stream.flush()
            logger.info("eval phase=%s summary=%s", label, summary)

        eval_prompts = make_prompts(EVAL_SIZE, seed=EVAL_SEED, split="eval")
        sync_rollout_weights()
        record_evaluation("base", rollout(eval_prompts))

        for step in range(MAX_STEPS):
            step_started = time.monotonic()
            prompts = make_prompts(
                BATCH_PROMPTS,
                seed=SEED,
                split="train",
                offset=step * BATCH_PROMPTS,
            )
            if step > 0:
                sync_rollout_weights()

            trajectories = rollout(prompts)
            if not trajectories:
                logger.warning("step %s produced no trajectories", step)
                continue

            value_out = policy.forward_only(
                inputs=trajectories,
                output_frame="response",
                output_fields=("arq_v_values", "arq_q_values"),
            )
            score_rows = [{"rewards": {"orm": {}}} for _ in trajectories]
            trajectories, advantage_summary = advantage(
                trajectories,
                scores=score_rows,
                value_out=value_out,
            )

            train_losses = []
            optimizer_steps = 0
            for _ in range(PPO_EPOCHS):
                order = list(range(len(trajectories)))
                random.shuffle(order)
                for start in range(0, len(order), max(POLICY_DEVICES, BATCH_PROMPTS)):
                    selected = order[start : start + max(POLICY_DEVICES, BATCH_PROMPTS)]
                    if not selected:
                        continue
                    outputs = policy.forward_backward(
                        inputs=[trajectories[index] for index in selected],
                        micro_batch_size=MICRO_BATCH_SIZE,
                        temperature=TEMPERATURE,
                    )
                    policy.clip_grad_and_step()
                    optimizer_steps += 1
                    loss = outputs.get("loss")
                    if loss is not None:
                        train_losses.append(float(loss.detach().cpu() if hasattr(loss, "detach") else loss))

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
                "step": step,
                "trajectories_per_update": BATCH_PROMPTS,
                "optimizer_epochs": PPO_EPOCHS,
                "optimizer_steps": optimizer_steps,
                "mean_train_loss": sum(train_losses) / len(train_losses) if train_losses else None,
                "arq_positive_token_id": arq.positive_token_id,
                "arq_negative_token_id": arq.negative_token_id,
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
