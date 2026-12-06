"""Core ARQ-PPO smoke without a sampler or external environment.

Set ``ARQ_SMOKE_WORLD_SIZE=2`` and ``ARQ_SMOKE_FSDP_SIZE=2`` to run the same
forward/backward/optimizer path under FSDP2.
"""

import math
import os

import torch
from peft import LoraConfig

import twinkle
from twinkle import DeviceGroup, DeviceMesh
from twinkle.advantage import ARQPPOAdvantage
from twinkle.arq import ARQConfig
from twinkle.model import TransformersModel
from twinkle.processor import InputProcessor
from twinkle.template import Template

MODEL_PATH = os.environ.get(
    "ARQ_SMOKE_MODEL",
    "/workspace/shared_assets/models/Qwen/Qwen3-0.6B",
)
WORLD_SIZE = int(os.environ.get("ARQ_SMOKE_WORLD_SIZE", "1"))
FSDP_SIZE = int(os.environ.get("ARQ_SMOKE_FSDP_SIZE", "1"))
DEVICE_TYPE = os.environ.get("ARQ_SMOKE_DEVICE_TYPE", "npu")
SAVE_CHECKPOINT = os.environ.get("ARQ_SMOKE_SAVE_CHECKPOINT", "0") == "1"


def _shift(values, fill):
    return list(values)[1:] + [fill]


def build_trajectory(tokenizer, value_token_ids, index=0):
    prompt_ids = tokenizer.encode(
        "Use the adjust tool to reach the target.",
        add_special_tokens=True,
    )
    action_ids = [
        tokenizer.encode("2", add_special_tokens=False)[-1],
        tokenizer.encode("3", add_special_tokens=False)[-1],
        tokenizer.encode("4", add_special_tokens=False)[-1],
    ]
    observation_id = tokenizer.encode("current", add_special_tokens=False)[-1]
    if value_token_ids.intersection(action_ids):
        raise RuntimeError("smoke action token collided with an ARQ value token")

    input_ids = prompt_ids + [action_ids[0], action_ids[1], observation_id, action_ids[2]]
    action_positions = [
        len(prompt_ids),
        len(prompt_ids) + 1,
        len(prompt_ids) + 3,
    ]
    in_labels = [-100] * len(input_ids)
    in_mask = [0] * len(input_ids)
    for position in action_positions:
        in_labels[position] = input_ids[position]
        in_mask[position] = 1
    labels = _shift(in_labels, -100)
    completion_mask = _shift(in_mask, 0)
    return {
        "episode_id": f"arq-smoke-{index}",
        "group_key": index,
        "messages": [
            {"role": "system", "content": "Use tools when needed."},
            {"role": "user", "content": "Reach the target."},
        ],
        "input_ids": input_ids,
        "labels": labels,
        "completion_mask": completion_mask,
        "response_token_ids": [input_ids[position] for position in action_positions],
        "response_positions": [position - 1 for position in action_positions],
        "rollout_logps": [0.0] * len(action_positions),
        "arq_turn_rewards": [0.0, 0.5],
        "arq_turn_dones": [False, True],
    }


def main():
    if FSDP_SIZE <= 0 or WORLD_SIZE % FSDP_SIZE:
        raise ValueError(
            f"ARQ_SMOKE_FSDP_SIZE must divide ARQ_SMOKE_WORLD_SIZE, "
            f"got {FSDP_SIZE} and {WORLD_SIZE}"
        )
    mesh = DeviceMesh.from_sizes(
        world_size=WORLD_SIZE,
        fsdp_size=FSDP_SIZE,
        dp_size=WORLD_SIZE // FSDP_SIZE,
    )
    if WORLD_SIZE == 1:
        twinkle.initialize(mode="local", global_device_mesh=mesh)
        remote_group = None
    else:
        groups = [
            DeviceGroup(
                name="policy",
                ranks=list(range(WORLD_SIZE)),
                device_type=DEVICE_TYPE,
            )
        ]
        twinkle.initialize(
            mode="ray",
            nproc_per_node=WORLD_SIZE,
            groups=groups,
            lazy_collect=False,
        )
        remote_group = "policy"

    template = Template(MODEL_PATH, max_length=256, truncation_strategy="delete")
    tokenizer = template.tokenizer
    arq = ARQConfig.from_tokenizer(
        tokenizer,
        positive_token="<|vision_start|>",
        negative_token="<|vision_end|>",
        reward_max=2.0,
    )

    policy = TransformersModel(
        model_id=MODEL_PATH,
        device_mesh=mesh,
        remote_group=remote_group,
        mixed_precision="bf16",
        gradient_checkpointing=False,
    )
    policy.add_adapter_to_model(
        "default",
        LoraConfig(
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            modules_to_save=["lm_head"],
        ),
        gradient_accumulation_steps=1,
    )
    policy.set_optimizer("AdamW", lr=1e-5)
    policy.set_processor(InputProcessor, padding_free=False)
    policy.set_template(template)
    policy.set_loss(
        "ARQPPOLoss",
        positive_token_id=arq.positive_token_id,
        negative_token_id=arq.negative_token_id,
        value_temperature=arq.value_temperature,
        reward_max=arq.reward_max,
        q_loss_coef=1.0,
        vf_coef=1.0,
    )

    trajectories = [
        build_trajectory(tokenizer, set(arq.value_token_ids), index)
        for index in range(WORLD_SIZE)
    ]
    value_out = policy.forward_only(
        inputs=trajectories,
        output_frame="response",
        output_fields=("arq_v_values", "arq_q_values"),
    )
    old_v = value_out["arq_v_values"][0]
    old_q = value_out["arq_q_values"][0]
    print("old_v", old_v, "old_q", old_q)  # noqa: T201

    advantage = ARQPPOAdvantage(normalize=False, reward_max=arq.reward_max)
    rows, summary = advantage._estimate(
        trajectories,
        [trajectory["rollout_logps"] for trajectory in trajectories],
        [{"rewards": {"orm": {"task": 0.5}}} for _ in trajectories],
        ref_out=None,
        teacher_out=None,
        old_out=None,
        value_out=value_out,
    )
    print("advantage", summary)  # noqa: T201

    outputs = policy.forward_backward(
        inputs=rows,
        micro_batch_size=1,
        temperature=1.0,
    )
    loss = outputs["loss"]

    def scalar_loss(value):
        if isinstance(value, (list, tuple)):
            return [scalar_loss(item) for item in value]
        return float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)

    loss_values = scalar_loss(loss)
    flat_losses = loss_values if isinstance(loss_values, list) else [loss_values]
    if not flat_losses or not all(math.isfinite(value) for value in flat_losses):
        raise RuntimeError(f"ARQ smoke produced non-finite loss: {loss_values}")
    policy.clip_grad_and_step()
    print("step_ok", loss_values)  # noqa: T201
    if SAVE_CHECKPOINT:
        checkpoint = os.environ.get("ARQ_SMOKE_CHECKPOINT", "arq-smoke-fsdp2")
        policy.save(checkpoint)
        policy.load(checkpoint, load_optimizer=False)
        print("checkpoint_roundtrip_ok", checkpoint)  # noqa: T201


if __name__ == "__main__":
    main()
