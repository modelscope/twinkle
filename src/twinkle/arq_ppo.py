# Copyright (c) ModelScope Contributors. All rights reserved.
"""High-level ARQ-PPO setup and update helpers.

Most users should start with :meth:`ARQPPOTrainer.attach`. The lower-level
``ARQConfig``, ``ARQPPOLoss`` and ``ARQPPOAdvantage`` APIs remain public for
experiments that need to replace one stage of the pipeline.
"""

from __future__ import annotations
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from twinkle.advantage.arq_ppo import ARQPPOAdvantage
from twinkle.arq import ARQ_OUTPUT_FIELDS, ARQConfig


def _disable_tied_word_embeddings(config):
    """Untie flat and nested HF configs without replacing ``text_config``."""
    config.tie_word_embeddings = False
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        text_config.tie_word_embeddings = False
    return config


@dataclass(frozen=True)
class ARQPPOConfig:
    """One source of truth for the common ARQ-PPO training knobs.

    ``value_temperature`` and ``reward_max`` are shared by value readout,
    targets and loss. ``gamma`` / ``gae_lambda`` belong to turn-level targets.
    The remaining PPO fields have the same meaning as ``ARQPPOLoss``.
    """

    positive_token_id: int
    negative_token_id: int
    value_temperature: float = 1.0
    reward_max: float = 1.0
    gamma: float = 1.0
    gae_lambda: float = 0.95
    normalize: bool = True
    reward_weights: Sequence[float] | None = None
    env_reward_weight: float = 1.0
    epsilon: float = 0.2
    epsilon_high: float | None = None
    beta: float = 0.0
    entropy_coef: float = 0.0
    cliprange_value: float = 0.2
    vf_coef: float = 1.0
    q_loss_coef: float = 1.0
    policy_advantage: str = "v_gae"
    logprob_chunk_size: int = 128

    def __post_init__(self) -> None:
        self.readout_config()
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"ARQ gamma must be in [0, 1], got {self.gamma}")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError(f"ARQ gae_lambda must be in [0, 1], got {self.gae_lambda}")
        if self.env_reward_weight < 0:
            raise ValueError("ARQ env_reward_weight must be non-negative")
        if self.epsilon < 0 or (self.epsilon_high is not None and self.epsilon_high < 0):
            raise ValueError("ARQ PPO clip ranges must be non-negative")
        if self.beta < 0 or self.entropy_coef < 0:
            raise ValueError("ARQ KL and entropy coefficients must be non-negative")
        if self.cliprange_value < 0 or self.vf_coef < 0 or self.q_loss_coef < 0:
            raise ValueError("ARQ value clip/loss coefficients must be non-negative")
        if self.policy_advantage not in {"v_gae", "q_minus_v"}:
            raise ValueError(f"ARQ policy_advantage must be 'v_gae' or 'q_minus_v', got {self.policy_advantage!r}")
        if self.logprob_chunk_size < 1:
            raise ValueError("ARQ logprob_chunk_size must be positive")

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        *,
        positive_token: str | None = None,
        negative_token: str | None = None,
        positive_token_id: int | None = None,
        negative_token_id: int | None = None,
        **kwargs: Any,
    ) -> ARQPPOConfig:
        """Resolve value tokens from a tokenizer and apply optional overrides."""
        readout = ARQConfig.from_tokenizer(
            tokenizer,
            positive_token=positive_token,
            negative_token=negative_token,
            positive_token_id=positive_token_id,
            negative_token_id=negative_token_id,
            value_temperature=kwargs.pop("value_temperature", 1.0),
            reward_max=kwargs.pop("reward_max", 1.0),
        )
        return cls(
            positive_token_id=readout.positive_token_id,
            negative_token_id=readout.negative_token_id,
            value_temperature=readout.value_temperature,
            reward_max=readout.reward_max,
            **kwargs,
        )

    def readout_config(self) -> ARQConfig:
        """Return the low-level value-token readout configuration."""
        return ARQConfig(
            positive_token_id=self.positive_token_id,
            negative_token_id=self.negative_token_id,
            value_temperature=self.value_temperature,
            reward_max=self.reward_max,
        )

    def mask_sampling_params(self, params):
        """Suppress the value tokens in an existing ``SamplingParams``."""
        return self.readout_config().mask_sampling_params(params)

    def loss_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for direct ``ARQPPOLoss`` construction."""
        return {
            "positive_token_id": self.positive_token_id,
            "negative_token_id": self.negative_token_id,
            "epsilon": self.epsilon,
            "epsilon_high": self.epsilon_high,
            "beta": self.beta,
            "entropy_coef": self.entropy_coef,
            "cliprange_value": self.cliprange_value,
            "vf_coef": self.vf_coef,
            "q_loss_coef": self.q_loss_coef,
            "value_temperature": self.value_temperature,
            "reward_max": self.reward_max,
            "logprob_chunk_size": self.logprob_chunk_size,
        }

    def advantage_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for direct ``ARQPPOAdvantage`` construction."""
        return {
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "normalize": self.normalize,
            "reward_weights": self.reward_weights,
            "env_reward_weight": self.env_reward_weight,
            "reward_max": self.reward_max,
            "policy_advantage": self.policy_advantage,
        }

    @property
    def vllm_hf_overrides(self):
        """Required vLLM HF override for an independently trained LM head."""
        return _disable_tied_word_embeddings


@dataclass
class ARQPPOUpdate:
    """Result of one high-level ARQ-PPO update."""

    trajectories: list[dict[str, Any]]
    advantage_summary: dict[str, Any]
    losses: list[float] = field(default_factory=list)
    loss_components: list[dict[str, float]] = field(default_factory=list)
    optimizer_steps: int = 0


class ARQPPOTrainer:
    """Configure and update a policy without exposing the internal data flow.

    The class is a facade, not a second training engine. It builds the same
    ``ARQPPOLoss`` and ``ARQPPOAdvantage`` objects used by the low-level API.
    """

    def __init__(
        self,
        config: ARQPPOConfig,
        *,
        advantage: ARQPPOAdvantage | None = None,
        policy=None,
    ) -> None:
        self.config = config
        self.advantage = advantage or ARQPPOAdvantage(**config.advantage_kwargs())
        self.policy = policy

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        *,
        positive_token: str | None = None,
        negative_token: str | None = None,
        positive_token_id: int | None = None,
        negative_token_id: int | None = None,
        advantage: ARQPPOAdvantage | None = None,
        **kwargs: Any,
    ) -> ARQPPOTrainer:
        """Build the common setup directly from a tokenizer."""
        return cls(
            ARQPPOConfig.from_tokenizer(
                tokenizer,
                positive_token=positive_token,
                negative_token=negative_token,
                positive_token_id=positive_token_id,
                negative_token_id=negative_token_id,
                **kwargs,
            ),
            advantage=advantage,
        )

    @classmethod
    def attach(
        cls,
        policy,
        tokenizer,
        *,
        positive_token: str | None = None,
        negative_token: str | None = None,
        positive_token_id: int | None = None,
        negative_token_id: int | None = None,
        lora_targets=None,
        adapter_name: str = "default",
        gradient_accumulation_steps: int = 1,
        lora_kwargs: dict[str, Any] | None = None,
        configure_processor: bool = True,
        **config_kwargs: Any,
    ) -> ARQPPOTrainer:
        """Bind ARQ to a policy and apply all required one-time configuration."""
        trainer = cls.from_tokenizer(
            tokenizer,
            positive_token=positive_token,
            negative_token=negative_token,
            positive_token_id=positive_token_id,
            negative_token_id=negative_token_id,
            **config_kwargs,
        )
        if lora_targets is not None:
            trainer.add_lora(
                policy,
                lora_targets,
                adapter_name=adapter_name,
                gradient_accumulation_steps=gradient_accumulation_steps,
                **(lora_kwargs or {}),
            )
        trainer.configure_policy(policy, configure_processor=configure_processor)
        return trainer

    @property
    def value_token_ids(self) -> tuple[int, int]:
        return self.config.readout_config().value_token_ids

    def configure_policy(self, policy, *, configure_processor: bool = True):
        """Set the required processor and ARQ loss on a TrainableModel."""
        if configure_processor:
            from twinkle.processor import InputProcessor

            policy.set_processor(InputProcessor, padding_free=False)
        policy.set_loss("ARQPPOLoss", **self.config.loss_kwargs())
        self.policy = policy
        return policy

    def lora_config(
        self,
        target_modules,
        *,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        head_module: str = "lm_head",
        **kwargs: Any,
    ):
        """Create a LoRA config that always trains the independent LM head."""
        from peft import LoraConfig

        modules_to_save = list(kwargs.pop("modules_to_save", ()) or ())
        if head_module not in modules_to_save:
            modules_to_save.append(head_module)
        return LoraConfig(
            target_modules=target_modules,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            modules_to_save=modules_to_save,
            **kwargs,
        )

    def add_lora(
        self,
        policy,
        target_modules,
        *,
        adapter_name: str = "default",
        gradient_accumulation_steps: int = 1,
        **lora_kwargs: Any,
    ):
        """Attach ARQ-compatible LoRA without repeating ``modules_to_save``."""
        policy.add_adapter_to_model(
            adapter_name,
            self.lora_config(target_modules, **lora_kwargs),
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        return policy

    @property
    def vllm_hf_overrides(self):
        return self.config.vllm_hf_overrides

    def mask_sampling_params(self, params):
        """Suppress both value tokens and enforce the single-rollout contract."""
        if int(getattr(params, "num_samples", 1)) != 1:
            raise ValueError("ARQ-PPO requires SamplingParams(num_samples=1)")
        return self.config.mask_sampling_params(params)

    def sampling_params(self, **kwargs: Any):
        """Build ``SamplingParams`` with ARQ's fixed single-rollout contract."""
        from twinkle.data_format import SamplingParams

        requested_samples = int(kwargs.pop("num_samples", 1))
        if requested_samples != 1:
            raise ValueError("ARQ-PPO requires num_samples=1")
        params = SamplingParams(num_samples=1, **kwargs)
        return self.mask_sampling_params(params)

    def prepare_batch(
        self,
        policy,
        trajectories,
        *,
        scores=None,
        output_frame: str = "response",
    ):
        """Read pre-update V/Q and write ARQ targets onto the trajectories."""
        rows = list(trajectories)
        if not rows:
            raise ValueError("ARQ-PPO update requires at least one trajectory")
        value_out = policy.forward_only(
            inputs=rows,
            output_frame=output_frame,
            output_fields=ARQ_OUTPUT_FIELDS,
        )
        score_rows = list(scores) if scores is not None else [{"rewards": {"orm": {}}} for _ in rows]
        return self.advantage(
            rows,
            scores=score_rows,
            value_out=value_out,
        )

    def train_batch(
        self,
        policy,
        trajectories,
        *,
        scores=None,
        epochs: int = 1,
        micro_batch_size: int = 1,
        batch_size: int | None = None,
        temperature: float = 1.0,
        shuffle: bool = True,
        seed: int | None = None,
        optimizer_step: bool = True,
        output_frame: str = "response",
    ) -> ARQPPOUpdate:
        """Run pre-update V/Q, advantage estimation and PPO backward/step."""
        if epochs < 1:
            raise ValueError("ARQ-PPO epochs must be positive")
        if micro_batch_size < 1:
            raise ValueError("ARQ-PPO micro_batch_size must be positive")
        if batch_size is not None and batch_size < 1:
            raise ValueError("ARQ-PPO batch_size must be positive")

        rows, advantage_summary = self.prepare_batch(
            policy,
            trajectories,
            scores=scores,
            output_frame=output_frame,
        )
        rows = list(rows)
        rng = random.Random(seed)
        selected_size = batch_size or len(rows)
        losses: list[float] = []
        loss_components: list[dict[str, float]] = []
        optimizer_steps = 0
        for _ in range(epochs):
            order = list(range(len(rows)))
            if shuffle:
                rng.shuffle(order)
            for start in range(0, len(order), selected_size):
                selected = order[start : start + selected_size]
                if not selected:
                    continue
                outputs = policy.forward_backward(
                    inputs=[rows[index] for index in selected],
                    micro_batch_size=micro_batch_size,
                    temperature=temperature,
                )
                if optimizer_step:
                    policy.clip_grad_and_step()
                    optimizer_steps += 1
                loss = outputs.get("loss") if isinstance(outputs, dict) else None
                if loss is not None:
                    losses.extend(_flatten_loss(loss))
                if isinstance(outputs, dict) and outputs.get("channel_loss"):
                    loss_components.append(
                        {
                            name: _flatten_loss(value[0])[0]
                            for name, value in outputs["channel_loss"].items()
                            if _flatten_loss(value[0])
                        }
                    )
        return ARQPPOUpdate(
            trajectories=rows,
            advantage_summary=advantage_summary,
            losses=losses,
            loss_components=loss_components,
            optimizer_steps=optimizer_steps,
        )

    def train(self, trajectories, **kwargs: Any) -> ARQPPOUpdate:
        """Run an update against the policy bound by ``attach`` or ``configure_policy``."""
        if self.policy is None:
            raise RuntimeError("ARQPPOTrainer has no policy; use ARQPPOTrainer.attach(...) first")
        return self.train_batch(self.policy, trajectories, **kwargs)


def _flatten_loss(value: Any) -> list[float]:
    if isinstance(value, (list, tuple)):
        flattened: list[float] = []
        for item in value:
            flattened.extend(_flatten_loss(item))
        return flattened
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    try:
        return [float(value)]
    except (TypeError, ValueError):
        return []


__all__ = ["ARQPPOConfig", "ARQPPOTrainer", "ARQPPOUpdate"]
