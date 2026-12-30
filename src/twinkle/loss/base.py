# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle.data_format import InputFeature, LossOutput, ModelOutput


class Loss:

    require_logits = False
    #: True when the objective normalizes over the whole vocabulary rather than a TP shard.
    requires_full_vocab_logits = False
    #: True when this loss can compute over TP-sharded vocab logits without a full gather.
    accepts_vocab_parallel_logits = False
    require_entropy = False
    require_logps = True
    require_values = False
    #: True when the loss consumes last hidden states + the lm_head module instead of materialised
    #: logits; it MUST fall back to materialised logits when ``outputs`` carries no ``lm_head``.
    fused_lm_head = False
    #: Mean-reduced sample losses weight micro-batches with ``micro_batch_scale``.
    sample_mean_micro_batches = False
    #: True when the loss is elementwise over token positions and accepts a packed
    #: ``[1, total_tokens]`` batch without unpacking sequences first.
    accepts_packed_sequences = False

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

    def sample_mean_micro_batch_scale(self,
                                      inputs: list[InputFeature],
                                      indices: list[int],
                                      *,
                                      batch_size: int | None = None) -> float:
        """Sample-weighted micro-batch fraction, using precollated package counts when present."""
        from twinkle.processor.precollate import precollated_sample_counts
        counts = precollated_sample_counts(inputs)
        if counts is not None:
            return sum(counts[index] for index in indices) / sum(counts)
        total = len(inputs) if batch_size is None else batch_size
        return len(indices) / total

    def micro_batch_kwargs(self, kwargs, indices, batch_size):
        """Keep sample-aligned loss inputs in the same order as the selected model inputs."""
        from twinkle.model.micro_batch import select_batch

        return {key: select_batch(value, indices, batch_size) for key, value in kwargs.items()}

    def batch_normalizer(self, inputs: list[InputFeature]):
        """Return this batch's additive reduction denominator, or ``None`` for mean-reduced losses."""
        return None
