# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle.data_format import InputFeature, LossOutput, ModelOutput


class Loss:

    require_logits = False
    #: True when the objective normalizes over the whole vocabulary rather than a TP shard.
    requires_full_vocab_logits = False
    require_entropy = False
    require_logps = True
    require_values = False
    #: True when the loss consumes last hidden states + the lm_head module instead of materialised
    #: logits; it MUST fall back to materialised logits when ``outputs`` carries no ``lm_head``.
    fused_lm_head = False

    def __call__(self, inputs: InputFeature, outputs: ModelOutput, **kwargs) -> LossOutput:
        ...

    def validate_inputs(self, inputs, **kwargs) -> None:
        """Reject a batch before any rank starts its forward pass.

        Loss implementations whose alignment rules can fail per sample override
        this hook. The default accepts every batch.
        """
        return None

    def micro_batch_scale(self, inputs: list[InputFeature], indices: list[int]) -> float:
        if len(indices) == len(inputs):
            return 1.0
        raise NotImplementedError(
            f'{self.__class__.__name__} does not support micro-batching, including dynamic batching')

    def micro_batch_kwargs(self, kwargs, indices, batch_size):
        """Keep sample-aligned loss inputs in the same order as the selected model inputs."""
        from twinkle.model.micro_batch import select_batch

        return {key: select_batch(value, indices, batch_size) for key, value in kwargs.items()}

    def batch_normalizer(self, inputs: list[InputFeature]):
        """Return this batch's additive reduction denominator, or ``None`` for mean-reduced losses."""
        return None

    @property
    def supports_streaming(self) -> bool:
        """Whether one optimizer update may be split into independently normalized chunks."""
        return False

    @property
    def streaming_unsupported_reason(self) -> str:
        return f'{type(self).__name__} does not define an additive streaming reduction.'

    def streaming_normalizer(self, inputs: list[InputFeature]):
        """Return ``(units, local_scale)`` for a multi-RPC streaming update.

        ``units`` is the additive denominator of the objective over this chunk.
        ``local_scale`` converts the chunk's local aggregate to its unnormalized additive
        value. Losses that cannot preserve their full-batch semantics across independently
        normalized chunks must leave ``supports_streaming`` false.
        """
        raise NotImplementedError(self.streaming_unsupported_reason)
