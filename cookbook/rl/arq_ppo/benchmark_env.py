"""Shared deterministic environments and prompt schedules for the ARQ-PPO comparison."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from dataclasses import replace
from functools import lru_cache
from math import gcd
from typing import Any

from twinkle.data_format import pack_user_data, user_data_get
from twinkle_agentic.envs.base import Env, StepResult

ENV_NAME = os.environ.get("ARQ_ENV", "counting")
MAX_TURNS = int(os.environ.get("ARQ_MAX_TURNS", "8"))
REWARD_MAX = float(os.environ.get("ARQ_REWARD_MAX", "2.0"))
NO_TOOL_PENALTY = float(os.environ.get("ARQ_NO_TOOL_PENALTY", "-2.0"))
FAILED_TOOL_PENALTY = float(os.environ.get("ARQ_FAILED_TOOL_PENALTY", "-1.0"))
FEW_SHOT = os.environ.get("ARQ_FEW_SHOT", "1").lower() not in {"0", "false", "no"}
EVAL_TEMPERATURE = float(os.environ.get("ARQ_EVAL_TEMPERATURE", "0.0"))
EVAL_TOP_P = float(os.environ.get("ARQ_EVAL_TOP_P", "1.0"))

MIN_DISTANCE = 2
MAX_DISTANCE = 10
MIN_DELTA = -2
MAX_DELTA = 2

_SPLIT_SALT = {
    "train": 0x54524149,  # TRAI
    "eval": 0x4556414C,  # EVAL
}


class CountingEnv(Env):
    """A bounded arithmetic environment that requires several tool turns."""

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
        reward = REWARD_MAX - 0.1 if solved else -0.1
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
                    "description": f"Add an integer delta in [{MIN_DELTA}, {MAX_DELTA}] to the current value.",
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


class WorkflowEnv(Env):
    """A four-stage inventory workflow with ordered dependencies.

    The model looks up a product, chooses reserve/backorder from the returned
    stock, creates an invoice for the requested quantity, then ships with both
    returned identifiers. Each correct step exposes a small dense reward; the
    final step exposes the task reward.
    """

    def _open(self, trajectory):
        user_data = (trajectory or {}).get("user_data")
        state = {
            "product": str(user_data_get(user_data, "product", "")),
            "quantity": int(user_data_get(user_data, "quantity", 0)),
            "stock": int(user_data_get(user_data, "stock", 0)),
            "sku": str(user_data_get(user_data, "sku", "")),
            "reservation": str(user_data_get(user_data, "reservation", "")),
            "invoice": str(user_data_get(user_data, "invoice", "")),
            "stage": 0,
            "steps": 0,
        }
        return state, StepResult(observation=f"product={state['product']}, quantity={state['quantity']}")

    def _step(self, state, tool_name, arguments):
        state["steps"] += 1
        exhausted = state["steps"] >= MAX_TURNS - 1
        if state["stage"] == 0 and tool_name != "catalog":
            return StepResult(
                observation="expected catalog",
                reward=-0.2,
                done=exhausted,
            )

        if state["stage"] == 0:
            product = str(arguments.get("product", ""))
            if product != state["product"]:
                return StepResult(
                    observation=f"unknown product: {product}",
                    reward=-0.2,
                    done=exhausted,
                )
            state["stage"] = 1
            return StepResult(
                observation=f"sku={state['sku']}, stock={state['stock']}",
                reward=0.1,
                done=False,
            )

        if state["stage"] == 1:
            expected = "reserve" if state["stock"] >= state["quantity"] else "backorder"
            if tool_name != expected:
                return StepResult(
                    observation=f"expected {expected}; got {tool_name}",
                    reward=-0.2,
                    done=exhausted,
                )
            sku = str(arguments.get("sku", ""))
            if expected == "reserve":
                try:
                    quantity = int(arguments.get("quantity", 0))
                except (TypeError, ValueError):
                    quantity = 0
                valid = sku == state["sku"] and quantity == state["quantity"]
                detail = f"sku={sku}, quantity={quantity}"
            else:
                try:
                    shortfall = int(arguments.get("shortfall", 0))
                except (TypeError, ValueError):
                    shortfall = 0
                valid = sku == state["sku"] and shortfall == state["quantity"] - state["stock"]
                detail = f"sku={sku}, shortfall={shortfall}"
            if not valid:
                return StepResult(
                    observation=(
                        f"{expected} rejected: {detail}; use sku={state['sku']} "
                        f"and the exact requested amount"
                    ),
                    reward=-0.2,
                    done=exhausted,
                )
            state["stage"] = 2
            return StepResult(
                observation=f"reservation={state['reservation']}",
                reward=0.1,
                done=False,
            )

        if state["stage"] == 2:
            if tool_name != "invoice":
                return StepResult(
                    observation="expected invoice",
                    reward=-0.2,
                    done=exhausted,
                )
            try:
                quantity = int(arguments.get("quantity", 0))
            except (TypeError, ValueError):
                quantity = 0
            if quantity != state["quantity"]:
                return StepResult(
                    observation=f"invoice rejected: use quantity={state['quantity']}",
                    reward=-0.2,
                    done=exhausted,
                )
            state["stage"] = 3
            return StepResult(
                observation=f"invoice={state['invoice']}",
                reward=0.1,
                done=False,
            )

        if state["stage"] == 3:
            if tool_name != "ship":
                return StepResult(
                    observation="expected ship",
                    reward=-0.2,
                    done=exhausted,
                )
        reservation = str(arguments.get("reservation", ""))
        invoice = str(arguments.get("invoice", ""))
        if reservation != state["reservation"] or invoice != state["invoice"]:
            return StepResult(
                observation=(
                    f"shipment rejected: use reservation={state['reservation']} and invoice={state['invoice']}"
                ),
                reward=-0.2,
                done=exhausted,
            )
        return StepResult(
            observation="order shipped; solved",
            reward=REWARD_MAX - 0.2,
            done=True,
        )

    def tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "catalog",
                    "description": "Look up a product and return its SKU and stock.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "product": {"type": "string", "description": "Product name from the user request."},
                        },
                        "required": ["product"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "backorder",
                    "description": "Backorder the missing quantity when catalog reports insufficient stock.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string", "description": "SKU returned by catalog."},
                            "shortfall": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Requested quantity minus available stock.",
                            },
                        },
                        "required": ["sku", "shortfall"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "reserve",
                    "description": "Reserve a returned SKU for the requested quantity.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string", "description": "SKU returned by catalog."},
                            "quantity": {"type": "integer", "minimum": 1, "description": "Requested quantity."},
                        },
                        "required": ["sku", "quantity"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "invoice",
                    "description": "Create the invoice after the requested quantity has been secured.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "quantity": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "The requested quantity.",
                            },
                        },
                        "required": ["quantity"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ship",
                    "description": "Ship the reservation and invoice returned by the environment.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reservation": {
                                "type": "string",
                                "description": "Reservation ID returned by reserve.",
                            },
                            "invoice": {
                                "type": "string",
                                "description": "Invoice ID returned by invoice.",
                            },
                        },
                        "required": ["reservation", "invoice"],
                    },
                },
            },
        ]


COUNTING_SYSTEM_PROMPT = (
    "You solve arithmetic tasks with the `adjust` tool. "
    "Each call accepts an integer delta from -2 to 2. "
    "Keep calling the tool until current equals target, then stop."
)

WORKFLOW_SYSTEM_PROMPT = (
    "You complete inventory orders with `catalog`, `reserve` or `backorder`, `invoice`, and `ship`. "
    "Call catalog first. If stock is enough, call reserve with the requested quantity; otherwise "
    "call backorder with the exact shortfall. Then call invoice with the requested quantity. "
    "Finally call ship with the returned reservation and invoice. Stop as soon as the environment "
    "reports solved."
)


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _few_shot_messages(env_name: str) -> list[dict[str, Any]]:
    """A completed example that teaches the small model the tool protocol."""
    if not FEW_SHOT:
        return []
    if env_name == "counting":
        messages = [
            {
                "role": "user",
                "content": "Example: start=0, target=4. Use adjust with deltas in [-2, 2].",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tool_call("example-counting-1", "adjust", {"delta": 2})],
            },
            {
                "role": "tool",
                "content": "current=2, target=4",
                "name": "adjust",
                "tool_call_id": "example-counting-1",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tool_call("example-counting-2", "adjust", {"delta": 2})],
            },
            {
                "role": "tool",
                "content": "current=4, target=4 solved",
                "name": "adjust",
                "tool_call_id": "example-counting-2",
            },
        ]
    elif env_name == "workflow":
        messages = [
            {
                "role": "user",
                "content": "Example: order 2 widget. Use catalog, the correct inventory tool, invoice, then ship.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tool_call("example-workflow-1", "catalog", {"product": "widget"})],
            },
            {
                "role": "tool",
                "content": "sku=SKU-EXAMPLE-1, stock=5",
                "name": "catalog",
                "tool_call_id": "example-workflow-1",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tool_call(
                        "example-workflow-2",
                        "reserve",
                        {"sku": "SKU-EXAMPLE-1", "quantity": 2},
                    )
                ],
            },
            {
                "role": "tool",
                "content": "reservation=RSV-EXAMPLE-1",
                "name": "reserve",
                "tool_call_id": "example-workflow-2",
            },
        ]
    else:
        raise ValueError(f"unknown ARQ_ENV: {env_name!r}")
    for message in messages:
        message["few_shot"] = True
    return messages


_PRODUCTS = ("widget", "sensor", "battery", "adapter", "cable", "module")
_SPLIT_POOL_SIZE = 1200


@lru_cache(maxsize=1)
def _counting_catalog() -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (start, distance, direction)
        for start in range(-40, 41)
        for distance in range(MIN_DISTANCE, MAX_DISTANCE + 1)
        for direction in (-1, 1)
    )


@lru_cache(maxsize=1)
def _workflow_catalog() -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (product, quantity, order_code)
        for product in _PRODUCTS
        for quantity in range(1, 5)
        for order_code in range(1000, 1100)
    )


def make_env(env_name: str | None = None) -> Env:
    name = env_name or ENV_NAME
    if name == "counting":
        return CountingEnv()
    if name == "workflow":
        return WorkflowEnv()
    raise ValueError(f"unknown ARQ_ENV: {name!r}")


def _split_rng(seed: int, split: str, task_index: int, repeat: int = 0) -> random.Random:
    if split not in _SPLIT_SALT:
        raise ValueError(f"unknown prompt split: {split!r}")
    namespaced = (int(seed) ^ _SPLIT_SALT[split]) * 1_000_003
    namespaced += int(task_index) + int(repeat) * 1_000_009
    return random.Random(namespaced)


def _pick_isolated_task(seed: int, split: str, task_index: int, catalog: tuple[Any, ...]):
    if split == "train":
        pool = catalog[:_SPLIT_POOL_SIZE]
    elif split == "eval":
        pool = catalog[_SPLIT_POOL_SIZE:]
    else:
        raise ValueError(f"unknown prompt split: {split!r}")
    if task_index >= len(pool):
        raise ValueError(
            f"{split} task index {task_index} exceeds isolated pool size {len(pool)}; "
            "increase the catalog before extending the run"
        )
    step = (int(seed) | 1) % len(pool)
    while gcd(step, len(pool)) != 1:
        step = (step + 2) % len(pool)
    offset = int(seed) % len(pool)
    return pool[(offset + task_index * step) % len(pool)]


def make_prompts(
    batch_size: int,
    *,
    seed: int,
    split: str,
    offset: int = 0,
    env_name: str | None = None,
) -> list[dict[str, Any]]:
    """Build a deterministic prompt batch with train/eval separated by salt."""
    name = env_name or ENV_NAME
    prompts = []
    for index in range(batch_size):
        task_index = offset + index
        rng = _split_rng(seed, split, task_index)
        episode_id = f"{name}-{split}-{seed}-{task_index:06d}"
        if name == "counting":
            start, distance, direction = _pick_isolated_task(seed, split, task_index, _counting_catalog())
            target = start + direction * distance
            user_data = {"start": start, "target": target}
            messages = [
                {"role": "system", "content": COUNTING_SYSTEM_PROMPT},
                *_few_shot_messages(name),
                {
                    "role": "user",
                    "content": (
                        f"start={start}, target={target}, distance={distance}. "
                        f"Each adjust call must use delta in [{MIN_DELTA}, {MAX_DELTA}]. "
                        "Use multiple calls to reach the target."
                    ),
                },
            ]
        elif name == "workflow":
            product, quantity, order_code = _pick_isolated_task(seed, split, task_index, _workflow_catalog())
            stock = rng.randint(0, 4)
            suffix = rng.randint(1000, 9999)
            user_data = {
                "product": product,
                "quantity": quantity,
                "stock": stock,
                "request_id": f"ORD-{order_code}",
                "sku": f"SKU-{suffix}",
                "reservation": f"RSV-{suffix}",
                "invoice": f"INV-{suffix}",
            }
            messages = [
                {"role": "system", "content": WORKFLOW_SYSTEM_PROMPT},
                *_few_shot_messages(name),
                {
                    "role": "user",
                    "content": (
                        f"Inventory request {user_data['request_id']}: product={product}, quantity={quantity}. "
                        "Use catalog first. Reserve if stock is sufficient; otherwise backorder the exact "
                        "shortfall. Then create an invoice for the requested quantity. Ship only after both "
                        "the reservation and invoice are returned."
                    ),
                },
            ]
        else:
            raise ValueError(f"unknown ARQ_ENV: {name!r}")

        prompt: dict[str, Any] = {
            "episode_id": episode_id,
            "group_key": task_index,
            "sample_index": 0,
            "messages": messages,
            "user_data": pack_user_data(user_data),
        }
        if split == "eval":
            task_seed = (int(seed) ^ _SPLIT_SALT[split]) + task_index
            prompt["user_data"] = pack_user_data(
                {
                    **user_data,
                    "sampling_params": {"seed": task_seed & 0x7FFFFFFF},
                }
            )
        else:
            task_seed = ((int(seed) ^ _SPLIT_SALT[split]) * 1_000_003 + task_index) & 0x7FFFFFFF
            prompt["user_data"] = pack_user_data(
                {
                    **user_data,
                    "sampling_params": {"seed": task_seed},
                }
            )
        prompts.append(prompt)
    return prompts


def make_eval_prompts(
    batch_size: int,
    *,
    seed: int,
    repeats: int = 1,
    env_name: str | None = None,
) -> list[dict[str, Any]]:
    if repeats < 1:
        raise ValueError("eval repeats must be positive")
    name = env_name or ENV_NAME
    prompts: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for index, prompt in enumerate(make_prompts(batch_size, seed=seed, split="eval", env_name=name)):
            row = dict(prompt)
            row["episode_id"] = f"{prompt['episode_id']}-r{repeat}"
            row["sample_index"] = repeat
            row["group_key"] = index
            user_data = dict(row.get("user_data") or {})
            user_data["sampling_params"] = {
                "seed": ((int(seed) ^ _SPLIT_SALT["eval"]) * 1_000_003 + repeat * 1_000_009 + index) & 0x7FFFFFFF,
                "temperature": EVAL_TEMPERATURE,
                "top_p": EVAL_TOP_P,
            }
            row["user_data"] = pack_user_data(user_data)
            prompts.append(row)
    return prompts


def make_sampled_prompts(
    task_index: int,
    *,
    sample_count: int,
    seed: int,
    split: str = "train",
    env_name: str | None = None,
) -> list[dict[str, Any]]:
    """Repeat one task with independent sampling seeds for every method."""
    if sample_count < 1:
        raise ValueError(f"sample_count must be positive, got {sample_count}")
    base_prompt = make_prompts(
        1,
        seed=seed,
        split=split,
        offset=task_index,
        env_name=env_name,
    )[0]
    prompts = []
    for sample_index in range(sample_count):
        prompt = copy.deepcopy(base_prompt)
        prompt["episode_id"] = f"{base_prompt['episode_id']}-sample-{sample_index:02d}"
        prompt["group_key"] = task_index
        prompt["sample_index"] = sample_index
        prompt["group_attempt"] = 0
        user_data = dict(prompt.get("user_data") or {})
        user_data["sampling_params"] = {
            "seed": (int(seed) * 1_000_003 + int(task_index) * 10_007 + sample_index) & 0x7FFFFFFF,
        }
        prompt["user_data"] = pack_user_data(user_data)
        prompts.append(prompt)
    return prompts


def _task_fingerprint(prompt: dict[str, Any], env_name: str) -> tuple[Any, ...]:
    user_data = prompt.get("user_data")
    if env_name == "counting":
        return (
            env_name,
            int(user_data_get(user_data, "start", 0)),
            int(user_data_get(user_data, "target", 0)),
        )
    if env_name == "workflow":
        return (
            env_name,
            str(user_data_get(user_data, "request_id", "")),
            str(user_data_get(user_data, "product", "")),
            int(user_data_get(user_data, "quantity", 0)),
        )
    raise ValueError(f"unknown ARQ_ENV: {env_name!r}")


def split_fingerprints(
    count: int,
    *,
    seed: int,
    split: str,
    env_name: str | None = None,
) -> list[tuple[Any, ...]]:
    name = env_name or ENV_NAME
    prompts = make_prompts(count, seed=seed, split=split, env_name=name)
    return [_task_fingerprint(prompt, name) for prompt in prompts]


def assert_split_disjoint(
    *,
    train_seed: int,
    eval_seed: int,
    train_count: int,
    eval_count: int,
    env_name: str | None = None,
) -> None:
    name = env_name or ENV_NAME
    train_tasks = set(split_fingerprints(train_count, seed=train_seed, split="train", env_name=name))
    eval_tasks = set(split_fingerprints(eval_count, seed=eval_seed, split="eval", env_name=name))
    overlap = train_tasks.intersection(eval_tasks)
    if overlap:
        examples = sorted(overlap, key=repr)[:5]
        raise ValueError(f"{name} train/eval overlap is not allowed: {examples}")


def eval_set_digest(*, seed: int, count: int, env_name: str | None = None) -> str:
    name = env_name or ENV_NAME
    payload = sorted(split_fingerprints(count, seed=seed, split="eval", env_name=name), key=repr)
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _normalize_arguments(arguments: Any) -> dict[str, Any] | None:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    return arguments if isinstance(arguments, dict) else None


def rollout_is_solved(row: dict[str, Any]) -> bool:
    """Success is an environment observation, never assistant or system text."""
    return any(
        not message.get("few_shot")
        and message.get("role") == "tool"
        and isinstance(message.get("content"), str)
        and "solved" in message["content"]
        for message in row.get("messages") or ()
    )


def _rollout_tool_calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for message in row.get("messages") or ():
        if message.get("few_shot"):
            continue
        calls.extend(call for call in message.get("tool_calls") or () if isinstance(call, dict))
    return calls


def finalize_rollout_rewards(
    rows: list[dict[str, Any]],
    *,
    env_name: str | None = None,
) -> list[dict[str, Any]]:
    """Add a terminal failure penalty so silent no-ops cannot beat tool attempts."""
    name = env_name or ENV_NAME
    if name not in {"counting", "workflow"}:
        raise ValueError(f"unknown ARQ_ENV: {name!r}")
    for row in rows:
        if row.get("arq_terminal_reward_applied"):
            continue
        turn_rewards = [float(value) for value in (row.get("arq_turn_rewards") or ())]
        if not turn_rewards:
            turn_rewards = [0.0]
        solved = rollout_is_solved(row)
        penalty = 0.0
        if not solved:
            penalty = NO_TOOL_PENALTY if not _rollout_tool_calls(row) else FAILED_TOOL_PENALTY
            turn_rewards[-1] += penalty
        row["arq_turn_rewards"] = turn_rewards
        turn_dones = [bool(value) for value in (row.get("arq_turn_dones") or ())]
        if len(turn_dones) != len(turn_rewards):
            turn_dones = [False] * len(turn_rewards)
        turn_dones[-1] = True
        row["arq_turn_dones"] = turn_dones
        rewards = dict(row.get("rewards") or {})
        rewards["env"] = sum(turn_rewards)
        row["rewards"] = rewards
        row["arq_terminal_reward_applied"] = True
        row["arq_terminal_penalty"] = penalty
    return rows


def tool_call_is_valid(tool_name: str, arguments: Any, env_name: str | None = None) -> bool:
    name = env_name or ENV_NAME
    arguments = _normalize_arguments(arguments)
    if arguments is None:
        return False
    if name == "counting":
        try:
            delta = int(arguments.get("delta"))
        except (TypeError, ValueError):
            return False
        return tool_name == "adjust" and MIN_DELTA <= delta <= MAX_DELTA
    if name == "workflow":
        if tool_name == "catalog":
            return isinstance(arguments.get("product"), str) and bool(arguments["product"])
        if tool_name == "reserve":
            try:
                quantity = int(arguments.get("quantity"))
            except (TypeError, ValueError):
                return False
            return isinstance(arguments.get("sku"), str) and bool(arguments["sku"]) and quantity >= 1
        if tool_name == "backorder":
            try:
                shortfall = int(arguments.get("shortfall"))
            except (TypeError, ValueError):
                return False
            return isinstance(arguments.get("sku"), str) and bool(arguments["sku"]) and shortfall >= 1
        if tool_name == "invoice":
            try:
                quantity = int(arguments.get("quantity"))
            except (TypeError, ValueError):
                return False
            return quantity >= 1
        if tool_name == "ship":
            return (
                isinstance(arguments.get("reservation"), str)
                and bool(arguments["reservation"])
                and isinstance(arguments.get("invoice"), str)
                and bool(arguments["invoice"])
            )
        return False
    raise ValueError(f"unknown ARQ_ENV: {name!r}")


def summarize_rollouts(
    rows: list[dict[str, Any]],
    value_token_ids: set[int],
    *,
    env_name: str | None = None,
) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("rollout produced no trajectories")
    name = env_name or ENV_NAME
    solved = []
    tool_calls = 0
    invalid_tool_calls = 0
    value_token_hits = 0
    rewards = []
    turns = []
    for row in rows:
        row_solved = rollout_is_solved(row)
        for message in row.get("messages") or ():
            if message.get("few_shot"):
                continue
            for call in message.get("tool_calls") or ():
                tool_calls += 1
                function = call.get("function") or {}
                if not tool_call_is_valid(function.get("name"), function.get("arguments"), env_name=name):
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
        "env_name": name,
    }


def evaluation_sampling_params(params, *, seed: int):
    """Return eval params with one fixed seed when the caller has no task override."""
    return replace(params, seed=seed)


__all__ = [
    "COUNTING_SYSTEM_PROMPT",
    "CountingEnv",
    "ENV_NAME",
    "EVAL_TEMPERATURE",
    "EVAL_TOP_P",
    "FAILED_TOOL_PENALTY",
    "FEW_SHOT",
    "MAX_TURNS",
    "NO_TOOL_PENALTY",
    "REWARD_MAX",
    "WORKFLOW_SYSTEM_PROMPT",
    "WorkflowEnv",
    "assert_split_disjoint",
    "eval_set_digest",
    "evaluation_sampling_params",
    "finalize_rollout_rewards",
    "make_env",
    "make_eval_prompts",
    "make_prompts",
    "make_sampled_prompts",
    "rollout_is_solved",
    "split_fingerprints",
    "summarize_rollouts",
    "tool_call_is_valid",
]
