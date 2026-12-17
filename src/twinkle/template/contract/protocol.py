# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from twinkle.data_format import Trajectory
from .types import DecodeContext, DecodedResponse, EncodedRow, InputOrderRow


@runtime_checkable
class DatasetTemplate(Protocol):

    def encode(self,
               sample=None,
               add_generation_prompt=None,
               *,
               intent=None,
               engine='vllm',
               return_length=False,
               **kwargs):
        ...

    def batch_encode(self,
                     trajectories,
                     add_generation_prompt=None,
                     *,
                     intent=None,
                     engine='vllm',
                     return_length=False,
                     **kwargs):
        ...

    def check(self, trajectory: Trajectory) -> Trajectory | None:
        ...

    def batch_check(self, trajectories: list[Trajectory]) -> list[Trajectory | None]:
        ...


@runtime_checkable
class PromptEncoder(Protocol):

    def encode(self,
               sample=None,
               add_generation_prompt=None,
               *,
               intent=None,
               engine='vllm',
               return_length=False,
               **kwargs):
        ...

    def encode_prompt(self, sample, *, backend: str = 'vllm', add_generation_prompt: bool = True) -> Trajectory:
        ...


@runtime_checkable
class Continuation(Protocol):

    def append_completion(
        self,
        prompt,
        tokens: list[int],
        *,
        appended_as: str = 'completion',
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> Trajectory:
        ...

    def render_delta(
        self,
        messages_before: list[dict[str, Any]],
        appended: list[dict[str, Any]],
        *,
        gen_prompt_before: bool,
        gen_prompt_after: bool,
        tools: list[dict[str, Any]] | None = None,
        engine: bool = False,
        backend: str = 'vllm',
    ) -> list[int]:
        ...

    def finalize_appended_features(self, input_features: list[InputOrderRow]) -> list[EncodedRow]:
        ...


@runtime_checkable
class ResponseDecoder(Protocol):

    def decode(self, token_ids, *, context=None, **kwargs):
        ...

    def decode_response(self,
                        token_ids: list[int],
                        *,
                        context: DecodeContext | None = None,
                        **kwargs) -> DecodedResponse:
        ...

    def decode_message(self,
                       token_ids: list[int],
                       *,
                       context: DecodeContext | None = None,
                       structured_calls=None,
                       **kwargs) -> DecodedResponse:
        ...


@runtime_checkable
class BatchHooks(Protocol):

    def prepare_row(self, row: dict[str, Any]) -> dict[str, Any]:
        ...

    def media_keys(self, feature: dict[str, Any]):
        ...

    def bind_model(self, model):
        ...

    def replace(self, **overrides):
        ...

    def pop_media(self, row: dict[str, Any]) -> dict[str, Any]:
        ...

    def collate_media(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        ...

    def finalize_batch(self, inputs: dict[str, Any]) -> dict[str, Any]:
        ...


@runtime_checkable
class ModelHook(Protocol):

    def pre_forward_hook(self, model, args, kwargs):
        ...


@runtime_checkable
class BatchTemplate(BatchHooks, Protocol):
    pass


@runtime_checkable
class SamplerTemplate(PromptEncoder, Continuation, ResponseDecoder, Protocol):
    pass


@runtime_checkable
class TemplateProtocol(DatasetTemplate, SamplerTemplate, ModelHook, Protocol):
    pass
