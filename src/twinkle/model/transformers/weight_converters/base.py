# Copyright (c) ModelScope Contributors. All rights reserved.
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class ExpertAdapterLayout:
    """How one PEFT ``ParamWrapper`` lays out the LoRA of a packed expert parameter.

    ``num_experts`` is the global expert count, also under expert parallel. ``swapped`` is the
    wrapper's ``_did_swap_in_out_features``: False means PEFT read the parameter as
    ``[experts, in, out]``, so for an ``[experts, out, in]`` parameter its ``lora_A`` spans the
    output features and its ``lora_B`` the input features.
    """
    parameter_name: str
    num_experts: int
    swapped: bool


class WeightConverter(ABC):
    """Convert gathered Transformers weights into the layout one rollout backend loads.

    ``receiver_keys`` are the receiver's state keys; a converter uses them to pick names the
    receiver actually exposes and to refuse an adapter target the receiver does not have. An empty
    or missing collection means the receiver did not report its keys, and nothing is checked.
    """

    @abstractmethod
    def __init__(self, config, model_dir):
        """Build the converter for one actor and its base checkpoint."""

    @classmethod
    def supports_config(cls, config) -> bool:
        return True

    @abstractmethod
    def convert_base(
        self,
        weights: Iterable[tuple[str, 'Tensor']],
        *,
        receiver_keys: Collection[str] | None = None,
        expert_shards: Callable[['Tensor'], Iterable[tuple[int, 'Tensor']]] | None = None,
    ) -> Iterator[tuple[str, 'Tensor']]:
        """Convert base (or merged) weights named as the Transformers runtime names them.

        ``expert_shards`` yields ``(first global expert, EP-local tensor)`` for a packed expert
        parameter, so experts are visited in global order without gathering them on one device.
        """
        ...

    def adapter_layouts(self, model):
        return {}

    @abstractmethod
    def convert_adapter(
        self,
        weights: Iterable[tuple[str, 'Tensor']],
        *,
        receiver_keys: Collection[str] | None = None,
        expert_adapters: Mapping[str, ExpertAdapterLayout] | None = None,
    ) -> Iterator[tuple[str, 'Tensor']]:
        """Convert LoRA tensors named as a PEFT adapter file names them, without ``base_model.model.``.

        ``expert_adapters`` maps the module path of every ``ParamWrapper`` to its layout. A tensor
        the receiver would not apply raises instead of being dropped.
        """
        ...

    @abstractmethod
    def convert_adapter_config(self, peft_config: dict) -> dict:
        """The PEFT config matching the names :meth:`convert_adapter` produces."""
        ...
