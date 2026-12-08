"""Official MBPP splits and the current OpenEnv session contract for ARQ comparisons."""

import copy
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import json

from twinkle import remote_function
from twinkle.data_format import pack_user_data, user_data_get
from twinkle.utils import get_logger
from twinkle_agentic.envs import OpenEnvClient
from twinkle_agentic.envs.base import StepResult

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cookbook.rl.envs._openenv import SYSTEM_PROMPT, TOOL_SCHEMA, _last_line, _ok  # noqa: E402

logger = get_logger()

ENV_NAME = "mbpp"
MAX_TURNS = int(os.environ.get("ARQ_MAX_TURNS", "6"))
# Every turn may carry a +/-1 visible-test delta and the terminal score is in
# [0, 1]. Bound the complete episode return, not just its positive maximum.
REWARD_MAX = float(MAX_TURNS + 1)
OFFICIAL_SPLITS = {
    "prompt": range(1, 11),
    "test": range(11, 511),
    "validation": range(511, 601),
    "train": range(601, 975),
}


@lru_cache(maxsize=1)
def read_full_mbpp() -> tuple[dict[str, Any], ...]:
    from modelscope.hub.file_download import dataset_file_download

    path = dataset_file_download(dataset_id="opencompass/mbpp", file_path="mbpp.jsonl")
    with open(path, encoding="utf-8") as stream:
        rows = tuple(json.loads(line) for line in stream if line.strip())
    ids = sorted(int(row["task_id"]) for row in rows)
    if ids != list(range(1, 975)):
        raise ValueError(f"opencompass/mbpp must contain official task IDs 1-974, got {len(ids)} rows")
    return rows


def official_split(split: str) -> list[dict[str, Any]]:
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"unknown official MBPP split: {split!r}")
    allowed = set(OFFICIAL_SPLITS[split])
    rows = []
    for row in read_full_mbpp():
        task_id = int(row["task_id"])
        if task_id not in allowed:
            continue
        tests = list(row.get("test_list") or [])
        if not tests:
            raise ValueError(f"MBPP task {task_id} has no hidden tests")
        prompt = f"{row['text']}\n\nYour function must satisfy this call:\n{tests[0]}"
        rows.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "test_list": tests,
                "test_setup_code": row.get("test_setup_code") or "",
                "code": row.get("code") or "",
            }
        )
    expected = len(OFFICIAL_SPLITS[split])
    if len(rows) != expected:
        raise ValueError(f"MBPP {split} expected {expected} tasks, got {len(rows)}")
    return sorted(rows, key=lambda row: row["task_id"])


def _submit_solution(session, arguments):
    code = (arguments.get("code") or "").strip()
    if not code:
        return StepResult(observation="Error: 'code' argument is required.")
    session.submitted_code = code
    return StepResult(observation="Solution submitted.", done=True)


class MBPPCodeEnv(OpenEnvClient):
    """Current OpenEnv session API with per-session submissions and hidden-test scoring."""

    def __init__(self):
        super().__init__(
            env_name=os.environ.get("OPENENV_ENV_NAME", "coding_env"),
            base_url=os.environ.get("OPENENV_BASE_URL", "http://127.0.0.1:8000"),
            tools=[TOOL_SCHEMA[0]],
            message_timeout_s=float(os.environ.get("OPENENV_MESSAGE_TIMEOUT_S", "120")),
        )
        self.register_tool(TOOL_SCHEMA[1], _submit_solution)

    def _open(self, trajectory):
        state, result = super()._open(trajectory)
        sample = user_data_get((trajectory or {}).get("user_data"), "mbpp_payload")
        if not isinstance(sample, dict) or not sample.get("test_list"):
            raise ValueError("Process-MBPP requires mbpp_payload.test_list")
        state.visible_test = sample["test_list"][0]
        state.visible_setup_code = sample.get("test_setup_code") or ""
        state.process_pass_rate = 0.0
        return state, result

    @staticmethod
    def _visible_test_pass(session) -> bool:
        try:
            if session.visible_setup_code and not _ok(session.execute({"code": session.visible_setup_code})):
                return False
            expression = session.visible_test.strip()
            if expression.startswith("assert "):
                expression = expression[len("assert ") :]
            result = session.execute({"code": f"print({expression})"})
            return _ok(result) and _last_line(getattr(result.observation, "stdout", "")) == "True"
        except Exception:
            return False

    def _step(self, state, tool_name, arguments):
        result = super()._step(state, tool_name, arguments)
        if tool_name != "run_python":
            return result
        previous = float(state.process_pass_rate)
        current = 1.0 if self._visible_test_pass(state) else 0.0
        state.process_pass_rate = current
        result.reward = current - previous
        result.info = dict(result.info or {})
        result.info["process_pass_rate"] = current
        result.info["process_reward"] = result.reward
        return result

    @remote_function(enable_continous_work=True, sticky_key="episode_id")
    def score_episode(self, episode_id: str, test_list: list[str], setup_code: str = "") -> dict[str, Any]:
        session = self._session(episode_id).state
        solution = getattr(session, "submitted_code", None)
        total = len(test_list)
        passed = 0
        if solution:
            try:
                if _ok(session.execute({"code": solution})):
                    if not setup_code or _ok(session.execute({"code": setup_code})):
                        for test in test_list:
                            expression = test.strip()
                            if expression.startswith("assert "):
                                expression = expression[len("assert ") :]
                            result = session.execute({"code": f"print({expression})"})
                            if _ok(result) and _last_line(getattr(result.observation, "stdout", "")) == "True":
                                passed += 1
            except Exception as error:
                return {
                    "reward": 0.0,
                    "pass_rate": 0.0,
                    "passed": 0,
                    "total": total,
                    "submitted": True,
                    "error": f"{type(error).__name__}: {error}",
                }
        pass_rate = passed / total if total else 0.0
        if total and passed == total:
            reward = 1.0
        elif solution:
            reward = 0.1 + 0.4 * pass_rate
        else:
            reward = 0.0
        return {
            "reward": reward,
            "pass_rate": pass_rate,
            "passed": passed,
            "total": total,
            "submitted": bool(solution),
        }


def make_env() -> MBPPCodeEnv:
    return MBPPCodeEnv()


def score_episode_end(trajectory, env: MBPPCodeEnv, episode_id: str):
    sample = user_data_get(trajectory.get("user_data"), "mbpp_payload")
    if not isinstance(sample, dict):
        raise ValueError("MBPP trajectory is missing user_data.mbpp_payload")
    return env.score_episode(episode_id, sample["test_list"], sample["test_setup_code"])


def finalize_rollout_rewards(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach the same terminal hidden-test score to every training method."""
    for row in rows:
        outcome = row.get("episode_end")
        if not isinstance(outcome, dict) or "reward" not in outcome:
            raise RuntimeError(f"MBPP episode {row.get('episode_id')} has no hidden-test outcome")
        reward = float(outcome["reward"])
        turn_rewards = [float(value) for value in (row.get("arq_turn_rewards") or [])]
        if turn_rewards:
            turn_rewards[-1] += reward
        else:
            turn_rewards = [reward]
        turn_dones = [bool(value) for value in (row.get("arq_turn_dones") or [])]
        if len(turn_dones) != len(turn_rewards):
            turn_dones = [False] * len(turn_rewards)
        turn_dones[-1] = True
        row["arq_turn_rewards"] = turn_rewards
        row["arq_turn_dones"] = turn_dones
        rewards = dict(row.get("rewards") or {})
        rewards["env"] = reward
        row["rewards"] = rewards
        row["mbpp_pass_rate"] = float(outcome["pass_rate"])
        row["mbpp_submitted"] = bool(outcome["submitted"])
        row["mbpp_process_reward"] = sum(turn_rewards) - reward
    return rows


def _sampling_seed(seed: int, task_id: int, sample_index: int, split: str) -> int:
    salt = {"train": 0x54524149, "eval": 0x4556414C, "calibration": 0x43414C49}[split]
    return ((int(seed) ^ salt) * 1_000_003 + task_id * 10_007 + sample_index) & 0x7FFFFFFF


@lru_cache(maxsize=1)
def _few_shot_messages() -> tuple[dict[str, Any], ...]:
    """Official MBPP prompt-only tasks teach the tool protocol, never train/eval tasks."""
    messages = []
    for sample in official_split("prompt"):
        if sample["task_id"] not in (2, 3, 4):
            continue
        task_id = sample["task_id"]
        run_id = f"mbpp-prompt-{task_id}-run"
        submit_id = f"mbpp-prompt-{task_id}-submit"
        messages.extend(
            [
                {"role": "user", "content": sample["prompt"], "few_shot": True},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": run_id,
                            "type": "function",
                            "function": {"name": "run_python", "arguments": {"code": sample["code"]}},
                        }
                    ],
                    "few_shot": True,
                },
                {
                    "role": "tool",
                    "content": "Code executed successfully.",
                    "name": "run_python",
                    "tool_call_id": run_id,
                    "few_shot": True,
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": submit_id,
                            "type": "function",
                            "function": {"name": "submit_solution", "arguments": {"code": sample["code"]}},
                        }
                    ],
                    "few_shot": True,
                },
                {
                    "role": "tool",
                    "content": "Solution submitted.",
                    "name": "submit_solution",
                    "tool_call_id": submit_id,
                    "few_shot": True,
                },
            ]
        )
    return tuple(messages)


def _prompt(sample: dict[str, Any], *, seed: int, split: str, sample_index: int) -> dict[str, Any]:
    task_id = int(sample["task_id"])
    sampling_params = {"seed": _sampling_seed(seed, task_id, sample_index, split)}
    if split == "eval":
        sampling_params.update(temperature=0.0, top_p=1.0)
    return {
        "episode_id": f"mbpp-{split}-{seed}-{task_id}-sample-{sample_index}",
        "group_key": task_id,
        "group_attempt": 0,
        "sample_index": sample_index,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *_few_shot_messages(),
            {"role": "user", "content": sample["prompt"]},
        ],
        "user_data": pack_user_data(
            {
                "mbpp_payload": sample,
                "sampling_params": sampling_params,
            }
        ),
    }


def make_sampled_prompts(
    task_index: int, *, sample_count: int, seed: int, split: str = "train"
) -> list[dict[str, Any]]:
    if split != "train":
        raise ValueError("training rollout groups must use the official train split")
    samples = official_split("train")
    sample = samples[(int(seed) + task_index) % len(samples)]
    return [_prompt(copy.deepcopy(sample), seed=seed, split=split, sample_index=index) for index in range(sample_count)]


def make_eval_prompts(batch_size: int, *, seed: int, repeats: int = 1) -> list[dict[str, Any]]:
    samples = official_split("test")
    if not 1 <= batch_size <= len(samples) or repeats < 1:
        raise ValueError(f"MBPP eval size must be in [1, {len(samples)}] and repeats must be positive")
    return [
        _prompt(copy.deepcopy(sample), seed=seed, split="eval", sample_index=repeat)
        for repeat in range(repeats)
        for sample in samples[:batch_size]
    ]


def make_calibration_prompts(count: int, *, branches: int, seed: int) -> list[dict[str, Any]]:
    """Branch each fixed validation state into independent stochastic continuations."""
    samples = official_split("validation")
    if not 1 <= count <= len(samples) or branches < 2:
        raise ValueError(f"calibration requires 1-{len(samples)} states and at least two branches")
    return [
        _prompt(copy.deepcopy(sample), seed=seed, split="calibration", sample_index=branch)
        for sample in samples[:count]
        for branch in range(branches)
    ]


def eval_set_digest(*, seed: int, count: int) -> str:
    del seed  # The official test IDs are fixed; seed controls generation only.
    rows = official_split("test")[:count]
    payload = [(row["task_id"], row["prompt"], row["test_list"], row["test_setup_code"]) for row in rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def assert_split_disjoint(*, train_seed: int, eval_seed: int, train_count: int, eval_count: int) -> None:
    train_ids = {
        user_data_get(row["user_data"], "mbpp_payload")["task_id"]
        for step in range(train_count)
        for row in make_sampled_prompts(step, sample_count=1, seed=train_seed)
    }
    eval_ids = {
        user_data_get(row["user_data"], "mbpp_payload")["task_id"]
        for row in make_eval_prompts(eval_count, seed=eval_seed)
    }
    if train_ids & eval_ids:
        raise ValueError("official MBPP train/test splits overlap")


def summarize_rollouts(rows: list[dict[str, Any]], value_token_ids: set[int]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("rollout produced no trajectories")
    tool_calls = invalid_calls = value_hits = 0
    for row in rows:
        value_hits += sum(token in value_token_ids for token in row.get("response_token_ids", ()))
        for message in row.get("messages") or ():
            if message.get("few_shot"):
                continue
            for call in message.get("tool_calls") or ():
                tool_calls += 1
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = None
                if function.get("name") not in ("run_python", "submit_solution"):
                    invalid_calls += 1
                elif not isinstance(arguments, dict) or not str(arguments.get("code") or "").strip():
                    invalid_calls += 1
    rewards = [float((row.get("rewards") or {}).get("env", 0.0)) for row in rows]
    return {
        "task_ids": [user_data_get(row.get("user_data"), "mbpp_payload")["task_id"] for row in rows],
        "rows": len(rows),
        "success_rate": sum(reward >= 1.0 for reward in rewards) / len(rows),
        "mean_reward": sum(rewards) / len(rows),
        "mean_process_reward": sum(float(row.get("mbpp_process_reward", 0.0)) for row in rows) / len(rows),
        "test_pass_rate": sum(float(row.get("mbpp_pass_rate", 0.0)) for row in rows) / len(rows),
        "submission_rate": sum(bool(row.get("mbpp_submitted")) for row in rows) / len(rows),
        "mean_turns": sum(len(row.get("arq_turn_rewards") or []) for row in rows) / len(rows),
        "tool_calls": tool_calls,
        "invalid_tool_rate": invalid_calls / tool_calls if tool_calls else 0.0,
        "arq_value_token_hits": value_hits,
        "env_name": ENV_NAME,
    }


def verify_known_answer() -> dict[str, Any]:
    # Task 602 avoids non-standard AST builtins such as class Pair(object);
    # backend coverage is measured separately rather than hidden by this gate.
    sample = next(row for row in official_split("train") if row["task_id"] == 602)
    env = make_env()
    episode_id = "mbpp-known-answer-gate"
    trajectory = _prompt(sample, seed=0, split="train", sample_index=0)
    env.reset(episode_id, trajectory)
    try:
        env.step(episode_id, "submit_solution", {"code": sample["code"]})
        outcome = env.score_episode(episode_id, sample["test_list"], sample["test_setup_code"])
        if outcome["reward"] != 1.0 or outcome["pass_rate"] != 1.0:
            raise RuntimeError(f"known MBPP answer failed: {outcome}")
        logger.info("known MBPP answer outcome: %s", json.dumps(outcome, ensure_ascii=False))
        logger.info("MBPP_KNOWN_ANSWER_GATE_PASS")
        return outcome
    finally:
        env.close(episode_id)


def verify_process_reward() -> None:
    sample = next(row for row in official_split("train") if row["task_id"] == 602)
    env = make_env()
    episode_id = "process-mbpp-reward-gate"
    env.reset(episode_id, _prompt(sample, seed=0, split="train", sample_index=0))
    try:
        first = env.step(episode_id, "run_python", {"code": sample["code"]})
        second = env.step(episode_id, "run_python", {"code": sample["code"]})
        if first.reward != 1.0 or second.reward != 0.0:
            raise RuntimeError(f"unexpected process rewards: {first.reward}, {second.reward}")
        env.step(episode_id, "submit_solution", {"code": sample["code"]})
        outcome = env.score_episode(episode_id, sample["test_list"], sample["test_setup_code"])
        if outcome["reward"] != 1.0:
            raise RuntimeError(f"terminal score mismatch after process rewards: {outcome}")
        logger.info("PROCESS_MBPP_REWARD_GATE_PASS")
    finally:
        env.close(episode_id)


if __name__ == "__main__":
    verify_known_answer()
    verify_process_reward()
