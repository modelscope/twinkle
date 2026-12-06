# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import sys
from copy import copy
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from twinkle import DeviceMesh, Platform, remote_class, remote_function, torch_util
from twinkle.data_format import InputFeature, Trajectory
from twinkle.perf import timed
from twinkle.utils.transformers_utils import is_flash_attention_implementation

from .tasks import get_task_spec


@dataclass
class PackedSeqParams:
    """Local fallback of megatron's PackedSeqParams, field-compatible with megatron-core 0.20.

    Only used when megatron-core is NOT already imported in this process (the transformers
    backend): there the packed params never reach a megatron consumer, so the field set only
    needs to cover twinkle's own readers. A megatron process must NOT get this class -- mcore's
    TE attention derives its getattr list from ITS PackedSeqParams version, and a missing field
    (e.g. pad_between_seqs) crashes it. See _get_packed_seq_params for the switch.
    """
    qkv_format: str = None
    cu_seqlens_q: torch.Tensor = None
    cu_seqlens_kv: torch.Tensor = None
    cu_seqlens_q_padded: torch.Tensor = None
    cu_seqlens_kv_padded: torch.Tensor = None
    max_seqlen_q: int = None
    max_seqlen_kv: int = None
    # Fields required by newer megatron-core TE attention (dynamic CP)
    cp_group: object = None
    local_cp_size: int = None
    cp_singleton_group: object = None
    # Remaining megatron-core 0.20 fields (kept so an accidental megatron consumer in a
    # mixed setup still finds every attribute, mirroring the 0.20 dataclass).
    total_tokens: int = None
    seq_idx: torch.Tensor = None
    pad_between_seqs: bool = False
    cp_partition_mode: str = None
    tokens_per_sample: torch.Tensor = None
    cp_partition_route: torch.Tensor = None
    cp_scatter_cache: object = None


def _record_collated(inputs, padding_side: str) -> None:
    """Save the batch AFTER collation when ``TWINKLE_COLLATED_PROBE`` names a directory.

    The pre-collate seam (the trainer's per-sample dump) cannot see padding: it is the collator that
    introduces it, together with attention_mask and the padded loss_scale column. The contracts that
    need those -- padding carries weight 0.0, and attention_mask is 0 exactly where the row was
    padded -- are only checkable here, on the worker, after the whole pipeline has run.
    """
    import os
    root = os.environ.get('TWINKLE_COLLATED_PROBE')
    if not root:
        return
    import torch
    os.makedirs(root, exist_ok=True)
    rows = inputs if isinstance(inputs, list) else [inputs]
    row = rows[0] if rows else {}
    tensors = {}
    for key, value in row.items():
        if torch.is_tensor(value):
            tensors[key] = value.detach().to('cpu').contiguous()
        else:
            # Any column that reached the collator as a list/ndarray is a real column, whatever
            # its name: record every one that converts, so the probe shows the batch as the
            # model sees it rather than a hand-picked subset of it.
            try:
                tensors[key] = torch.as_tensor(value).detach().to('cpu').contiguous()
            except Exception:  # noqa # not numeric after all; the key list below still records it
                pass
    if not tensors:
        return
    index = len([n for n in os.listdir(root) if n.startswith('collated.')])
    ids = tensors.get('input_ids')
    torch.save({'tensors': tensors,
                'scalars': {'rows': int(ids.shape[0]) if ids is not None and ids.dim() >= 1 else len(rows),
                            'padding_side': padding_side,
                            'keys': {key: type(value).__name__ for key, value in row.items()}}},
               os.path.join(root, f'collated.{os.getpid()}.{index:05d}.pt'))


@remote_class()
class InputProcessor:
    padding_map = {
        "input_ids": 0,
        "mm_token_type_ids": 0,
        "inputs_embeds": 0.0,
        "attention_mask": 0,
        "labels": -100,
        "completion_mask": 0,
        "loss_scale": 0.0,
        "position_ids": -1,
        "length": -1,
        "pixel_values": 0.0,
        "image_grid_thw": 0,
        "pixel_values_videos": 0.0,
        "video_grid_thw": 0,
        "input_features": 0.0,
        "feature_attention_mask": 0,
        "routed_experts": 0,
        "replay_mask": 0,
    }

    # VLM fields to concatenate (not pad) in batch
    VLM_CONCAT_FIELDS = {
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
        "input_features",
        "input_features_mask",
        "feature_attention_mask",
        "grid_thws",
    }
    #: Every key the model reads off a processed row; anything else on an input row is dropped.
    FEATURE_KEYS = frozenset({
        "input_ids",
        "inputs_embeds",
        "attention_mask",
        "position_ids",
        "labels",
        "completion_mask",
        "loss_scale",
        "channel",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "cu_seqlens_q",
        "cu_seqlens_kv",
        "max_length_q",
        "max_length_k",
        "packed_seq_params",
        "routed_experts",
        "replay_mask",
        "mm_token_type_ids",
        "second_per_grid_ts",
    } | VLM_CONCAT_FIELDS)
    # Token columns ``pad_cp`` right-pads to the sequence alignment. Pad values come from
    # ``padding_map`` (labels -100, loss_scale 0, position_ids -1 keeps the pad inside the last
    # cu_seqlens segment -- all loss-neutral).
    _SEQ_ALIGN_FIELDS = (
        "input_ids", "position_ids", "attention_mask", "labels", "completion_mask", "loss_scale", "mm_token_type_ids",
    )

    def __init__(
        self,
        device_mesh: DeviceMesh | None = None,
        padding_free: bool = False,
        framework: Literal["transformers", "megatron"] = "transformers",
        seq_align_to: int | None = None,
        **kwargs,
    ):
        self.device_mesh = device_mesh
        #: Kernel alignment every sequence's token count must reach (megatron fp8/fp4 GEMMs: 16
        #: delayed/tensorwise, 32 mxfp8, 128 blockwise); ``pad_cp`` combines it with CP / SP. None
        #: or 1 disables it.
        self.seq_align_to = int(seq_align_to) if seq_align_to and seq_align_to > 1 else None
        # right is always used in training, and is fit for megatron
        self.padding_side = kwargs.get("padding_side", "right")
        self.padding_free = padding_free
        self.framework = framework
        self.process_pipeline = [
            self.prepare_inputs,
            self.pad_cp,
            self.align_routed_experts,
            self.collate_fn,
            self.pad_cp_batch,
            self.to_transformers_dict,
            self.add_extra_padding_free_args,
            self.prepare_gdn_padding_free_args,
            self.drop_causal_4d_mask,
            self.split_cp,
            self.prepare_outputs,
        ]

    @remote_function()
    @timed
    def __call__(self, inputs: InputFeature | list[InputFeature], **kwargs) -> InputFeature | list[InputFeature]:
        for pipe in self.process_pipeline:
            inputs = pipe(inputs, **kwargs)
        _record_collated(inputs, self.padding_side)
        return inputs

    def prepare_outputs(self, inputs: list[InputFeature], **kwargs) -> list[InputFeature] | InputFeature:
        if self.framework == "transformers":
            return inputs[0]
        else:
            for _input in inputs:
                if "position_ids" in _input and _input["position_ids"] is not None and _input["position_ids"].dim() > 2:
                    # megatron needs 3, 1, N
                    _input["position_ids"] = _input["position_ids"][1:]
            return inputs

    def prepare_inputs(self, inputs: list[InputFeature] | InputFeature, **kwargs) -> list[InputFeature]:
        metadata_keys = Trajectory.__annotations__.keys() - InputFeature.__annotations__.keys()

        def to_tensor(_input):
            metadata = metadata_keys | set(_input.get('_trajectory_columns', ()))
            # Project only the model view; the caller retains the complete trajectory.
            _input = {key: value for key, value in _input.items() if key not in metadata and not key.startswith('_')}
            for key in list(_input.keys()):
                value = _input[key]
                # Ray/pyarrow can return numpy or list scalars; normalize to tensors.
                # After distributed/datasets.map, labels/completion_mask may become numpy arrays or lists,
                # so tensor ops like labels != ignore_index or .to(device) would fail without this.
                if isinstance(value, np.ndarray):
                    value = torch.from_numpy(value)
                elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], (int, float, np.number)):
                    value = torch.tensor(value)
                elif (
                    key == "labels"
                    and isinstance(value, (int, float, np.number))
                    and not isinstance(value, (bool, np.bool_))
                ):
                    # seq_cls / regression / reranker emit ONE scalar label per sequence (a class index or
                    # a regression target), not a per-token sequence. The branches above only catch ndarray
                    # and numeric LIST values, so a bare scalar would fall through, get collated into a
                    # plain list/numpy [B] object, be skipped by to_device, and then blow up in the loss on
                    # `labels.to(device)` (numpy has no `.to`). Wrap it as a 1-element tensor so it rides the
                    # normal tensor path to a batched [B, 1] device tensor; SeqClsLoss reduces it back with
                    # view(-1) / squeeze. bool is excluded because it subclasses int.
                    value = torch.tensor([value])
                elif key == "position_ids" and not isinstance(value, torch.Tensor):
                    if value is None:
                        continue
                    value = torch.tensor(value)
                elif (isinstance(value, list)) and key in ("completion_mask", "mm_token_type_ids", "routed_experts"):
                    value = torch.tensor(value)
                elif key in self.VLM_CONCAT_FIELDS:
                    if value is None:
                        continue
                    if not isinstance(value[0], torch.Tensor):
                        value = [torch.tensor(v) for v in value]
                        value = torch.cat(value, dim=0)
                if isinstance(value, torch.Tensor):
                    value = value.to(Platform.get_local_device())
                    if value.dim() == 1:
                        value = value.unsqueeze(0)
                _input[key] = value
            if self.framework == 'megatron' and _input.get('position_ids') is None:
                input_ids = _input.get('input_ids')
                if input_ids is not None:
                    _input['position_ids'] = torch.arange(
                        input_ids.shape[-1], device=input_ids.device).unsqueeze(0)
            return _input

        return [to_tensor(_input) for _input in inputs]

    @staticmethod
    def token_level_labels(task):
        """Whether this task's labels are token-level (task registry: ``TaskSpec``)."""
        return get_task_spec(task).token_level_labels

    def postprocess_outputs(self, inputs, outputs, *, task='causal_lm', gather_fn=None, reduce_fn=None):
        """Task reduction, loss-tensor collection and packed layout restoration.

        Callbacks contain only communication; token selection and task semantics
        stay here. Without callbacks, both training backends keep their local path.
        The task's reduction method comes from the task registry (``TaskSpec.postprocess``).
        """
        spec = get_task_spec(task)
        if spec.postprocess is not None:
            inputs, outputs = getattr(self, spec.postprocess)(inputs, outputs, reduce_fn=reduce_fn)
        elif gather_fn is not None:
            inputs, outputs = gather_fn(inputs, outputs)
        return self.unpack_packed_sequences(inputs, outputs, task=task)

    @staticmethod
    def _packed_last_indices(position_ids: torch.Tensor, total_len: int) -> torch.Tensor:
        """For padding-free batches: per-segment last-token indices into a [1, total] sequence."""
        flat = position_ids.squeeze(0) if position_ids.dim() == 2 else position_ids
        starts = (flat == 0).nonzero(as_tuple=False).squeeze(-1)
        end_anchor = torch.tensor([total_len], device=flat.device, dtype=starts.dtype)
        boundaries = torch.cat([starts, end_anchor])
        return (boundaries[1:] - 1).long()

    def _postprocess_embedding(
        self, inputs: dict[str, Any], outputs: dict[str, Any], reduce_fn=None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Pool per-token features to per-sequence embeddings (last-valid-token).

        Build a one-hot end-token mask in the un-padded global frame, route it
        through the same pad+split as ``input_ids`` so it aligns with local
        features, pool locally, then ``all_reduce`` only the ``[n_seqs, H]``
        tensor across SP × RP. No feature gather; uniform across
        DP / Ulysses / zigzag-ring / padding-free.
        """
        features = outputs.get("features")
        assert features is not None, (
            "outputs['features'] missing; ensure TransformersEmbeddingPatch is applied for task='embedding'."
        )

        pooled, is_packed = self._pool_last_valid_token(features, inputs, reduce_fn=reduce_fn)

        # Normalize after pool+reduce so swapping pooling strategy (last/mean/CLS) stays mathematically correct.
        embeddings = F.normalize(pooled, p=2, dim=-1)

        outputs = copy(outputs)
        outputs.pop("features", None)
        outputs["embeddings"] = embeddings.contiguous()
        return inputs, outputs

    def _postprocess_generative_reranker(
        self, inputs: dict[str, Any], outputs: dict[str, Any], reduce_fn=None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reduce per-token generative-reranker scores ``[B, T, 1]`` to ``[n_seqs, 1]``.

        Symmetric with embedding pooling (same last-valid-token gather, SP/packed-aware), but the
        source is ``outputs['logits']`` -- the yes-minus-no score TransformersGenerativeRerankerPatch
        writes per token -- and there is NO L2 normalize: a relevance score is a scalar, not a
        direction. Mirrors legacy RerankerTrainer, which reads ``logits[batch, last_valid]``.
        """
        logits = outputs.get("logits")
        assert logits is not None, (
            "outputs['logits'] missing; ensure TransformersGenerativeRerankerPatch is applied and the "
            "reranker loss sets require_logits=True."
        )
        pooled, _ = self._pool_last_valid_token(logits, inputs, reduce_fn=reduce_fn)
        outputs = copy(outputs)
        outputs["logits"] = pooled.contiguous()
        return inputs, outputs

    def _postprocess_seq_cls(
        self, inputs: dict[str, Any], outputs: dict[str, Any], reduce_fn=None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Pool per-token seq_cls/reranker scores ``[B, T, num_labels]`` to ``[n_seqs, num_labels]``.

        Same last-valid-token logic as embedding/generative_reranker, packed-aware.
        TransformersValuePatch(squeeze_single=False) surfaces the per-token scores;
        this method reduces them so the loss sees one score per sequence.
        """
        logits = outputs.get("logits")
        assert logits is not None, (
            "outputs['logits'] missing; ensure TransformersValuePatch is applied for task='seq_cls'/'reranker'."
        )
        if logits.dim() == 2:
            if reduce_fn is not None and inputs.get('_sequence_layout') is not None:
                raise NotImplementedError('Sequence-parallel scoring requires a per-token score head')
            # A pre-pooled head (XLM-R-style ``*ForSequenceClassification`` pools the last valid
            # token INSIDE forward, before the score head) already answered one score per sequence;
            # the patch captured ``[n_seqs, num_labels]`` and there is nothing left to reduce.
            return inputs, outputs
        pooled, _ = self._pool_last_valid_token(logits, inputs, reduce_fn=reduce_fn)
        outputs = copy(outputs)
        outputs["logits"] = pooled.contiguous()
        return inputs, outputs

    def _pool_last_valid_token(
        self, features: torch.Tensor, inputs: dict[str, Any], reduce_fn=None
    ) -> tuple[torch.Tensor, bool]:
        """Gather the last valid token per sequence from ``[B, T, C]`` -> ``[n_seqs, C]``.

        Select endpoints in the unpadded global frame, then use the batch-local
        token index mapping to align the mask with local features. The optional
        callback reduces only the pooled tensor; this method does not own any
        process groups or sequence-splitting logic.
        """
        layout = inputs.get('_sequence_layout')
        if layout is not None:
            ref_pos = layout['position_ids']
        elif inputs.get("position_ids") is not None:
            ref_pos = inputs["position_ids"]
        else:
            # Standard padded batch: HF omits position_ids (it derives them internally).
            # Rebuild a position_ids-like reference (valid token -> its index, padding -> -1)
            # so the last-valid-token pooling below, which keys off ``ref_pos >= 0`` for
            # validity and a single ``== 0`` per row for packing detection, still works.
            T = features.shape[1]
            arange = torch.arange(T, device=features.device)
            am = inputs.get("attention_mask")
            if am is None:
                ref_pos = arange.expand(features.shape[0], T)
            else:
                if am.dim() >= 3:
                    am = am.reshape(am.shape[0], -1)[:, :T]
                ref_pos = torch.where(am.bool(), arange, arange.new_tensor(-1))
        if ref_pos.dim() == 3:
            ref_pos = ref_pos[0]
        attention_mask = inputs.get('attention_mask')
        if torch.is_tensor(attention_mask) and attention_mask.shape == ref_pos.shape:
            ref_pos = ref_pos.masked_fill(~attention_mask.bool(), -1)
        # Accept both flash-attn (cu_seq_lens_q) and Megatron (cu_seqlens_q) conventions.
        cu_seq_lens_q = inputs.get("cu_seq_lens_q", inputs.get("cu_seqlens_q"))

        is_packed = features.shape[0] == 1 and (cu_seq_lens_q is not None or int((ref_pos.reshape(-1) == 0).sum()) > 1)

        device, dtype = features.device, features.dtype
        T_real = ref_pos.shape[-1]

        if is_packed:
            if torch.is_tensor(cu_seq_lens_q) and cu_seq_lens_q.numel() >= 2:
                end_idx = (cu_seq_lens_q[1:].long() - 1).to(device)
            else:
                end_idx = self._packed_last_indices(ref_pos, T_real).to(device)
            n_seqs = end_idx.shape[0]
            batch_idx = torch.zeros_like(end_idx)
            target_idx = torch.arange(n_seqs, device=device)
            B_mask, n_targets = 1, n_seqs
        else:
            n_seqs = ref_pos.shape[0]
            # clamp_min(0) prevents negative indexing when a row is fully padded (sum == 0).
            indices = torch.arange(T_real, device=ref_pos.device).expand_as(ref_pos)
            end_idx = indices.masked_fill(ref_pos < 0, -1).amax(-1).clamp_min(0)
            batch_idx = torch.arange(n_seqs, device=device)
            target_idx = torch.zeros(n_seqs, dtype=torch.long, device=device)
            B_mask, n_targets = n_seqs, 1

        mask = torch.zeros(B_mask, T_real, n_targets, dtype=dtype, device=device)
        mask[batch_idx, end_idx, target_idx] = 1.0

        if layout is not None:
            indices = layout['indices']
            mask = mask.gather(1, indices.clamp_min(0).unsqueeze(-1).expand(-1, -1, n_targets))
            mask = mask * (indices >= 0).unsqueeze(-1)

        assert mask.shape[1] == features.shape[1], (
            f"mask seq-dim {mask.shape[1]} != features seq-dim {features.shape[1]}; "
            "sequence layout does not match local features."
        )

        pooled = torch.einsum("bth,btn->bnh", features, mask)
        pooled = pooled.squeeze(0) if is_packed else pooled.squeeze(1)

        if reduce_fn is not None:
            pooled = reduce_fn(pooled, torch.distributed.ReduceOp.SUM)

        return pooled, is_packed

    def pad_cp(self, inputs: list[InputFeature], **kwargs) -> list[InputFeature]:
        """Right-pad every token column so each sequence's length divides ``_seq_pad_divisor``.

        For CP > 1 Megatron's RoPE needs seq_len % (2 * cp) == 0 and the zigzag cut in ``split_cp``
        must stay legal, so a packed row is padded per cu_seqlens segment; with sequence parallel the
        whole row is padded to the TP size; with fp8/fp4 (``seq_align_to``) the kernels need the token
        count to reach their alignment, on a single process too. Runs before ``add_extra_padding_free_args``
        derives cu_seqlens, so the packed params describe the padded layout.
        Padded tokens carry labels -100 / loss_scale 0 and contribute no loss.
        """
        if self.framework != "megatron":
            return inputs
        divisor = self._seq_pad_divisor()
        if divisor <= 1:
            return inputs
        return [self._pad_row_to_seq_align(row, divisor) for row in inputs]

    def pad_cp_batch(self, inputs: list[InputFeature], **kwargs) -> list[InputFeature]:
        """Pad the COLLATED token tensors to ``_seq_pad_divisor``.

        ``pad_cp`` runs before ``collate_fn``, when a trajectory still carries no ``input_ids``
        tensor, so it cannot size the padding for RL rows assembled from prompt+response ids.
        Megatron's zigzag CP cut needs ``seq_len % (2 * cp) == 0``; extend every token column here,
        after collate and before ``add_extra_padding_free_args`` derives ``cu_seqlens``.
        """
        if self.framework != "megatron":
            return inputs
        divisor = self._seq_pad_divisor()
        if divisor <= 1:
            return inputs
        for batch in inputs:
            ref = batch.get("input_ids")
            if not torch.is_tensor(ref) or ref.ndim < 1:
                continue
            seq_len = ref.shape[-1]
            pad = (-seq_len) % divisor
            if not pad:
                continue
            for key, value in list(batch.items()):
                if not torch.is_tensor(value) or value.shape[-1] != seq_len:
                    continue
                if key == "labels":
                    batch[key] = F.pad(value, (0, pad), value=-100)
                elif key == "position_ids":
                    # v4's collate parity: continue the 2*cp position cycle for the pad tokens.
                    tail = torch.arange(divisor, dtype=value.dtype, device=value.device).repeat(pad // divisor + 1)[:pad]
                    tail = tail.view(*([1] * (value.ndim - 1)), -1).expand(*value.shape[:-1], pad)
                    batch[key] = torch.cat([value, tail], dim=-1)
                elif key == "attention_mask":
                    batch[key] = F.pad(value, (0, pad), value=0)
                else:
                    batch[key] = F.pad(value, (0, pad), value=0)
        return inputs

    def _seq_pad_divisor(self) -> int:
        """What every sequence's token count must divide: the kernel alignment combined with the CP
        zigzag split (2 * cp) or, without CP, the sequence-parallel TP shard."""
        mesh = self.device_mesh
        cp_size = mesh.cp_world_size if mesh is not None else 1
        tp_size = mesh.tp_world_size if mesh is not None else 1
        divisor = self.seq_align_to or 1
        if cp_size > 1:
            divisor = math.lcm(divisor, 2 * cp_size)
        elif mesh is not None and mesh.sequence_parallel and tp_size > 1:
            divisor = math.lcm(divisor, tp_size)
        return divisor

    def _seq_align_segments(self, row: InputFeature, seq_len: int) -> list[tuple]:
        """(start, end) token segments of a row: the cu_seqlens segments under CP, else the whole row."""
        cp_size = self.device_mesh.cp_world_size if self.device_mesh is not None else 1
        position_ids = row.get("position_ids")
        if cp_size <= 1 or position_ids is None:
            return [(0, seq_len)]
        pos = position_ids[:1] if position_ids.dim() >= 2 and position_ids.shape[0] > 1 else position_ids
        pos_f = pos.flatten()
        indices = torch.arange(pos_f.shape[0], device=pos_f.device, dtype=torch.int32)
        cu_seqlens = torch.cat([indices[pos_f == 0], torch.tensor(pos_f.shape, device=pos_f.device, dtype=torch.int32)])
        bounds = cu_seqlens.tolist()
        return list(zip(bounds[:-1], bounds[1:]))

    @staticmethod
    def _pad_token_column(value: torch.Tensor, segments: list[tuple], divisor: int, pad_value) -> torch.Tensor:
        pieces = []
        changed = False
        for start, end in segments:
            piece = value[..., start:end]
            length = end - start
            if length % divisor != 0:
                pad_len = divisor - length % divisor
                piece = torch.nn.functional.pad(piece, (0, pad_len), value=pad_value)
                changed = True
            pieces.append(piece)
        if not changed:
            return value
        return torch.cat(pieces, dim=-1) if len(pieces) > 1 else pieces[0]

    @staticmethod
    def _pad_4d_mask_to_seq_align(value: torch.Tensor, segments: list[tuple], divisor: int, pad_value) -> torch.Tensor:
        # The dense [B, 1, S, S] mask pads on BOTH the query and the key axis. The packed path never
        # carries a 4D mask -- the collator drops it -- so the per-segment cu_seqlens slicing cannot
        # apply; fail loudly on that invariant, same as split_cp does.
        if len(segments) > 1:
            raise ValueError('a 4D attention_mask cannot ride the packed CP padding; '
                             'the collator should have dropped it for the packed batch.')
        length = segments[0][1] - segments[0][0]
        if length % divisor != 0:
            pad_len = divisor - length % divisor
            value = torch.nn.functional.pad(value, (0, pad_len, 0, pad_len), value=pad_value)
        return value

    def _pad_row_to_seq_align(self, row: InputFeature, divisor: int) -> InputFeature:
        ref = row.get("input_ids")
        if ref is None:
            ref = row.get("position_ids")
        if ref is None or not torch.is_tensor(ref):
            return row
        seq_len = ref.shape[-1]
        segments = self._seq_align_segments(row, seq_len)
        for key in self._SEQ_ALIGN_FIELDS:
            value = row.get(key)
            # Scalar labels (seq_cls/embedding) and media payloads are not token columns.
            if value is None or not torch.is_tensor(value) or value.shape[-1] != seq_len:
                continue
            pad_value = self.padding_map.get(key, 0)
            if key == "attention_mask" and value.dim() == 4:
                row[key] = self._pad_4d_mask_to_seq_align(value, segments, divisor, pad_value)
            else:
                row[key] = self._pad_token_column(value, segments, divisor, pad_value)
        return row

    def split_cp(self, inputs: list[dict[str, Any]], **kwargs) -> list[dict[str, Any]]:
        if self.device_mesh is None:
            return inputs
        if self.framework == "transformers":
            return inputs

        def _split_cp(inputs: dict[str, Any]) -> dict[str, Any]:
            cp_size = self.device_mesh.cp_world_size
            cp_rank = self.device_mesh.cp_rank
            input_ids = inputs.get("input_ids")
            position_ids = inputs.get("position_ids")
            attention_mask = inputs.get("attention_mask")
            batch_labels = inputs.get("labels")
            packed_seq_params: PackedSeqParams = inputs.get("packed_seq_params")
            if packed_seq_params is not None:
                cu_seqlens_q = getattr(packed_seq_params, "cu_seqlens_q", None)
            else:
                cu_seqlens_q = None

            def split_cp_inputs(inputs: torch.Tensor, cu_seqlens: torch.Tensor | None, dim: int):
                if inputs is None:
                    return inputs
                if dim < 0:
                    dim = (dim + inputs.ndim) % inputs.ndim
                new_inputs = []
                for i in range(1 if cu_seqlens is None else (cu_seqlens.shape[0] - 1)):
                    if cu_seqlens is None:
                        val = inputs
                    else:
                        slices = [slice(None)] * inputs.ndim
                        slices[dim] = slice(cu_seqlens[i], cu_seqlens[i + 1])
                        val = inputs[tuple(slices)]
                    view_shape = (
                        *inputs.shape[:dim],
                        2 * cp_size,
                        val.shape[dim] // (2 * cp_size),
                        *inputs.shape[dim + 1 :],
                    )
                    val = val.view(view_shape)
                    index = torch.tensor(
                        [cp_rank, (2 * cp_size - cp_rank - 1)],
                        device=inputs.device,
                        dtype=torch.long,
                    )
                    val = val.index_select(dim, index)
                    view_shape = (*inputs.shape[:dim], -1, *inputs.shape[dim + 1 :])
                    new_inputs.append(val.view(view_shape))
                return torch.cat(new_inputs, dim=dim)

            if cp_size > 1:
                input_ids = split_cp_inputs(input_ids, cu_seqlens_q, dim=1)
                position_ids = split_cp_inputs(position_ids, cu_seqlens_q, dim=-1)
                if attention_mask is not None and attention_mask.dim() == 4:
                    # The dense [B, 1, S, S] mask must ride the SAME zigzag cut as the
                    # inputs on both the query and the key axis, or every CP rank sees a
                    # full-length mask over half-length sequences. Packed batches never
                    # carry a 4D mask (the collator drops it there), so the per-segment
                    # cu_seqlens path cannot apply -- fail loudly if that invariant breaks.
                    if cu_seqlens_q is not None:
                        raise ValueError(
                            'a 4D attention_mask cannot ride the packed CP split; the '
                            'collator should have dropped it for the packed batch.')
                    attention_mask = split_cp_inputs(attention_mask, None, dim=2)
                    attention_mask = split_cp_inputs(attention_mask, None, dim=3)
                batch_labels = split_cp_inputs(batch_labels, cu_seqlens_q, dim=1)

                completion_mask = inputs.get("completion_mask")
                if completion_mask is not None:
                    inputs["completion_mask"] = split_cp_inputs(completion_mask, cu_seqlens_q, dim=-1)

                loss_scale = inputs.get("loss_scale")
                if loss_scale is not None:
                    inputs["loss_scale"] = split_cp_inputs(loss_scale, cu_seqlens_q, dim=-1)

                mm_token_type_ids = inputs.get("mm_token_type_ids")
                if mm_token_type_ids is not None:
                    inputs["mm_token_type_ids"] = split_cp_inputs(mm_token_type_ids, cu_seqlens_q, dim=-1)

            inputs["input_ids"] = input_ids
            inputs["position_ids"] = position_ids
            inputs["attention_mask"] = attention_mask
            inputs["labels"] = batch_labels
            return inputs

        return [_split_cp(input) for input in inputs]

    def add_extra_padding_free_args(self, inputs: list[InputFeature], **kwargs) -> list[InputFeature]:
        for _inp in inputs:
            padding_free = bool(self.padding_free or self._any_packing([_inp]))
            if padding_free and self.framework == "megatron":
                _inp["packed_seq_params"] = self._get_packed_seq_params(_inp["position_ids"])
        return inputs

    def prepare_gdn_padding_free_args(self, inputs: list[InputFeature], **kwargs) -> list[InputFeature]:
        if self.framework != "transformers" or not kwargs.get("gdn_padding_free_enabled", False):
            return inputs
        padding_free = bool(self.padding_free or self._any_packing(inputs))
        if not padding_free or bool(kwargs.get("enable_sp", False)):
            return inputs

        hf_config = kwargs.get("hf_config")
        attn_implementation = getattr(hf_config, "_attn_implementation", None)
        if not is_flash_attention_implementation(attn_implementation):
            raise RuntimeError(
                "Transformers padding_free/packed batches require a FlashAttention backend; "
                f"got attn_implementation={attn_implementation!r}. SDPA/eager attention cannot isolate "
                "logical sequences after they are concatenated into one physical row."
            )

        for _inp in inputs:
            position_ids = _inp.get("position_ids")
            if position_ids is None or not torch.is_tensor(position_ids):
                continue
            packed_seq_params = self._get_packed_seq_params(position_ids)
            _inp["cu_seq_lens_q"] = packed_seq_params.cu_seqlens_q.to(dtype=torch.int32, device=position_ids.device)
            _inp["cu_seq_lens_k"] = packed_seq_params.cu_seqlens_kv.to(dtype=torch.int32, device=position_ids.device)
            _inp["max_length_q"] = int(packed_seq_params.max_seqlen_q)
            _inp["max_length_k"] = int(packed_seq_params.max_seqlen_kv)
        return inputs

    @staticmethod
    def _backend_builds_causal_mask(attention_mask_type: str | None) -> bool:
        return attention_mask_type == "causal" and Platform.get_platform().synthesizes_causal_mask()

    def drop_causal_4d_mask(self, inputs: list[InputFeature], **kwargs) -> list[InputFeature]:
        """Drop a dense mask when the accelerator synthesizes its causal mask."""
        if not self._backend_builds_causal_mask(kwargs.get("attention_mask_type")):
            return inputs
        for _inp in inputs:
            attention_mask = _inp.get("attention_mask")
            if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 4:
                _inp["attention_mask"] = None
        return inputs

    @staticmethod
    def _pad_sequence(sequences, padding_value, padding_side, concat=None):
        if padding_side == "right":
            from twinkle.utils import pad_and_stack_tensors

            return pad_and_stack_tensors(
                sequences, pad_value=padding_value, concat=concat if concat is not None else (sequences[0].dim() >= 2)
            )
        else:
            # left padding
            max_len = max([s.shape[0] for s in sequences])

            padded_sequences = []
            for seq in sequences:
                pad_length = max_len - seq.shape[0]
                pad_tuple = [0] * ((seq.dim() - 1) * 2) + [pad_length, 0]
                padded_seq = torch.nn.functional.pad(seq, tuple(pad_tuple), "constant", padding_value)
                padded_sequences.append(padded_seq)
            return torch.stack(padded_sequences)

    @staticmethod
    def _create_4d_attention_mask(attention_mask):
        seq_lens = [s.shape[0] for s in attention_mask]
        max_len = max(seq_lens)
        device = attention_mask[0].device
        attention_mask = torch.tril(
            torch.ones((len(seq_lens), max_len, max_len), dtype=torch.bool, device=device)
        ).view(len(seq_lens), 1, max_len, max_len)
        assert attention_mask.dtype is torch.bool, f"attention_mask.dtype: {attention_mask.dtype}"
        for i, seq_len in enumerate(seq_lens):
            attention_mask[i, :, :, seq_len:] = 0
        attention_mask = ~attention_mask
        return attention_mask

    @staticmethod
    def _get_packed_seq_params(position_ids):
        if position_ids.shape[0] > 1:
            position_ids = position_ids[:1]
        position_ids_f = position_ids.flatten()
        indices_q = torch.arange(position_ids_f.shape[0], device=position_ids_f.device, dtype=torch.int32)

        cu_seqlens = torch.cat(
            [
                indices_q[position_ids_f == 0],
                torch.tensor(position_ids_f.shape, device=position_ids_f.device, dtype=torch.int32),
            ]
        )

        max_length = cu_seqlens.diff().max()  # position_ids_f.max() + 1
        if 'megatron.core' in sys.modules:
            from megatron.core.packed_seq_params import PackedSeqParams as _PackedSeqParams
        else:
            _PackedSeqParams = PackedSeqParams
        packed = _PackedSeqParams(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=max_length,
            max_seqlen_kv=max_length,
            qkv_format="thd",
        )
        if Platform.get_platform().packs_padded_cu_seqlens():
            packed.cu_seqlens_q_padded = cu_seqlens
            packed.cu_seqlens_kv_padded = cu_seqlens

        return packed

    @staticmethod
    def _is_packed_position_ids(position_ids: "torch.Tensor") -> bool:
        """Detect packed sequences by multiple (0, 1, ...) resets in position_ids."""
        if position_ids is None or not isinstance(position_ids, torch.Tensor):
            return False
        pos = position_ids
        if pos.dim() == 3:
            pos = pos[0]  # mrope: [3, batch, seq]
        if pos.dim() == 1:
            pos = pos.unsqueeze(0)
        if pos.dim() != 2:
            return False
        for i in range(pos.shape[0]):
            row = pos[i]
            if int((row == 0).sum()) > 1 and int((row == 1).sum()) > 1:
                return True
        return False

    @staticmethod
    def _any_packing(inputs: list[InputFeature]):
        for _input in inputs:
            if InputProcessor._is_packed_position_ids(_input.get("position_ids")):
                return True
        return False

    @staticmethod
    def _unpack_by_position_ids(
        position_ids: "torch.Tensor",
        *tensors: "torch.Tensor",
        padding_values: list | None = None,
    ) -> "list[torch.Tensor]":
        """Split packed tensors into ``[num_seqs, max_seq_len, ...]``.

        Sequence boundaries are detected where ``position_ids`` resets to 0.
        Each tensor may have arbitrary trailing dimensions (e.g. ``[1, T]``
        for labels/logps or ``[1, T, V]`` for logits).

        Args:
            position_ids: ``[1, T]`` or ``[3, 1, T]`` (mrope) packed position ids.
            *tensors: Tensors to unpack; leading dims are squeezed to ``[T, ...]``.
            padding_values: Per-tensor fill value for right-padding (default 0).

        Returns:
            List of unpacked tensors, each ``[num_seqs, max_seq_len, ...]``.
        """
        pos = position_ids
        if pos.dim() == 3:
            pos = pos[0]  # mrope
        pos_flat = pos.view(-1)

        boundaries = (pos_flat == 0).nonzero(as_tuple=True)[0]
        total_len = pos_flat.shape[0]
        boundaries = torch.cat([boundaries, pos_flat.new_tensor([total_len])])
        n_seqs = boundaries.shape[0] - 1

        if padding_values is None:
            padding_values = [0] * len(tensors)

        results = []
        for tensor, pad_val in zip(tensors, padding_values, strict=False):
            # Normalize to [T, ...] (squeeze batch-1 dim if present)
            t = tensor.squeeze(0) if tensor.dim() >= 2 and tensor.shape[0] == 1 else tensor
            trailing = t.shape[1:]
            seqs = [t[boundaries[i] : boundaries[i + 1]] for i in range(n_seqs)]
            max_len = max(s.shape[0] for s in seqs)
            out = t.new_full((n_seqs, max_len, *trailing), pad_val)
            for i, s in enumerate(seqs):
                out[i, : s.shape[0]] = s
            results.append(out)
        return results

    def unpack_packed_sequences(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, Any] | None = None,
        task: str = "causal_lm",
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Unpack packed (padding_free) sequences into per-sequence batch format.

        Called after SP gather / CP gather, before loss computation.
        Unpacks ``labels``, ``completion_mask`` and any present output keys
        (``logps``, ``logits``) from ``[1, total_tokens, ...]`` to
        ``[num_sequences, max_seq_len, ...]``. Keys that are ``None`` are silently
        skipped.

        For ``task='embedding'`` the outputs are already pooled to ``[n_seqs, H]``
        by ``postprocess_outputs``, so this is a no-op. Same for
        ``task='generative_reranker'``, whose logits are already reduced to ``[n_seqs, 1]``,
        and ``task='seq_cls'``/``'reranker'``, whose per-token scores are pooled to
        ``[n_seqs, num_labels]`` by ``_postprocess_seq_cls``. In general every task whose
        registry spec has ``token_level_labels=False`` (outputs already reduced per sample)
        returns unchanged, decision included.
        """
        if not get_task_spec(task).token_level_labels:
            return inputs, outputs
        labels = inputs.get("labels")
        position_ids = inputs.get("position_ids")

        if labels is None or position_ids is None:
            return inputs, outputs
        if not self._is_packed_position_ids(position_ids):
            return inputs, outputs

        from copy import copy

        # (key, tensor, pad_value) for everything that must come back as
        # [num_sequences, max_seq_len]. ``channel`` stays sample-level metadata,
        # while ``loss_scale`` and ``completion_mask`` share the labels' index
        # space, so leaving them packed would hand the loss differently shaped
        # views of the same sequence.
        input_specs = [("labels", labels, -100)]
        if inputs.get("loss_scale") is not None:
            input_specs.append(("loss_scale", inputs["loss_scale"], self.padding_map["loss_scale"]))
        if inputs.get("completion_mask") is not None:
            input_specs.append(("completion_mask", inputs["completion_mask"], self.padding_map["completion_mask"]))
        output_specs = [
            (key, outputs[key], 0)
            for key in ("logps", "values", "entropies", "logits")
            if outputs and outputs.get(key) is not None
        ]

        specs = input_specs + output_specs
        unpacked = iter(
            self._unpack_by_position_ids(
                position_ids, *[tensor for _, tensor, _ in specs], padding_values=[pad for _, _, pad in specs]
            )
        )

        inputs = copy(inputs)
        for key, _, _ in input_specs:
            inputs[key] = next(unpacked)

        if output_specs:
            outputs = copy(outputs)
            for key, _, _ in output_specs:
                outputs[key] = next(unpacked)

        return inputs, outputs

    def unpack_inputs(self, inputs: list[dict[str, Any]], task: str = "causal_lm") -> list[dict[str, Any]]:
        """Unpack a list of packed microbatch inputs into per-sequence format.

        For ``task='embedding'`` this is a no-op since embedding outputs are
        already pooled to ``[n_seqs, H]`` upstream.
        """
        return [self.unpack_packed_sequences(inp, task=task)[0] for inp in inputs]

    @staticmethod
    def to_transformers_dict(inputs: list[InputFeature], **kwargs) -> list[InputFeature]:
        results = []
        for _input in inputs:
            output = {}
            for key in list(_input.keys()):
                if key not in InputProcessor.FEATURE_KEYS:
                    continue
                value = _input[key]
                if key == "channel" or isinstance(value, torch.Tensor) or not isinstance(value, (list, np.ndarray)):
                    output[key] = value
                else:
                    output[key] = np.array(value)
            results.append(InputFeature(**output))
        return results

    # when training on mixed text + multimodal data, some fields (e.g. mm_token_type_ids)
    # only exist on multimodal samples. We pad those fields for the missing samples instead of
    # letting collate blow up with a KeyError.
    def _fill_optional_sequence_fields(self, batch: list[InputFeature]) -> None:
        if len(batch) < 2:
            return
        seq_fields = set(self.padding_map) - set(self.VLM_CONCAT_FIELDS)
        present = {k for feat in batch for k in feat if k in seq_fields}
        for key in present:
            missing = [feat for feat in batch if feat.get(key) is None]
            if not missing or len(missing) == len(batch):
                continue  # all-present (no gap) or all-absent (nothing to align to) -> leave as is
            pad_value = self.padding_map[key]
            for feat in missing:
                input_ids = feat.get("input_ids")
                if input_ids is None:
                    continue
                # Match the row's device/dtype: prepare_inputs may already have moved rows to the
                # accelerator, and a CPU fill would break the cat inside the collate below.
                reference = input_ids if isinstance(input_ids, torch.Tensor) else None
                length = reference.shape[-1] if reference is not None else len(input_ids)
                device = reference.device if reference is not None else None
                shape = reference.shape if reference is not None else (length,)
                # completion_mask is the one field with a derivation rule: every other layer
                # (template, grpo, metric, ledger) reads "absent" as "whatever is scored is the
                # policy's own completion", so a zero fill would silently drop the row from the
                # loss instead of aligning it with the rest of the batch.
                labels = feat.get("labels") if key == "completion_mask" else None
                if labels is not None:
                    labels = labels if isinstance(labels, torch.Tensor) else torch.as_tensor(np.asarray(labels))
                    if labels.shape[-1] == length:
                        feat[key] = (labels.reshape(shape) != -100).to(dtype=torch.long, device=device)
                        continue
                feat[key] = torch.full(shape, pad_value, dtype=torch.long, device=device)

    #: Audio fields whose leading dim is the audio count under the per-audio-batched contract
    #: (see _collate_macro_batch); the blanket squeeze must not fold that dim away. The
    #: plane-masked contract instead RELIES on the squeeze folding a single-audio leading dim.
    #:
    #: TODO (template-layer cleanup): this constant and the probe in _collate_macro_batch are
    #: model knowledge that does not belong in a processor (task-related, model-agnostic). The
    #: field-name probe decides which model family produced the batch -- today only the qwen-side
    #: template emits ``feature_attention_mask`` and only the gemma-side template emits
    #: ``input_features_mask``, so the name is a proxy for the model -- and the reshape branch
    #: below bakes in the consuming model's layout (trailing singleton, mask expanded to the
    #: feature plane). End state: every template emits batch-concat-ready audio fields (dim-0
    #: concat yields the layout its model consumes: the gemma template applies the trailing
    #: singleton and the plane-expanded mask itself; the qwen-side shape already concatenates
    #: correctly), and this class drops the probe, this constant and both reshape branches,
    #: keeping only "audio fields skip the blanket squeeze and concat on dim 0". Land it with
    #: the template migration: the legacy gemma collator and test_multimodal assertions consume
    #: these fields and must change in the same commit.
    _PER_AUDIO_BATCHED_FIELDS = ("input_features", "feature_attention_mask")

    def _collate_macro_batch(
        self, inputs: list[InputFeature], *, omit_megatron_attention_mask: bool = False
    ) -> InputFeature:
        # Two mutually-exclusive audio contracts share the `input_features` field name and are told
        # apart by the mask field that rides alongside it -- the producer (the model's template)
        # emits one pair or the other, so the field name IS the contract marker:
        #   * plane-masked pairs `input_features` with `input_features_mask`: per-sample features
        #     are 2-D [plane0, plane1], the 1-D [plane0] mask is expanded to the feature plane, the
        #     features get a trailing singleton, and the batch folds into dim 0 (channels-last).
        #   * per-audio-batched pairs `input_features` with `feature_attention_mask`: per-sample
        #     features are [n_audios, freq, time] with a [n_audios, time] mask; the leading
        #     audio-count dim stays intact and the concat below stacks both on dim 0.
        # Detect the contract before the squeeze: the squeeze would strip the audio-count dim
        # ([1, freq, time] -> [freq, time]), the concat would then fold the audios into dim 0
        # ([freq*n, time, 1]), and the [n, time] mask could no longer describe the result.
        # TODO: this probe is a model-family check in disguise -- see _PER_AUDIO_BATCHED_FIELDS
        # for the cleanup plan.
        per_audio_batched = any("feature_attention_mask" in _input for _input in inputs)
        # Work on local copies so squeezing doesn't mutate the caller's original samples.
        squeezed = []
        for _input in inputs:
            _input = dict(_input)
            for key in list(_input.keys()):
                if isinstance(_input[key], torch.Tensor):
                    if per_audio_batched and key in self._PER_AUDIO_BATCHED_FIELDS:
                        continue  # keep the audio-count leading dim intact
                    _input[key] = _input[key].squeeze()
            squeezed.append(_input)
        inputs = squeezed
        self._fill_optional_sequence_fields(inputs)

        vlm_fields = {k: [] for k in self.VLM_CONCAT_FIELDS}
        text_inputs = []
        for inp in inputs:
            inp = dict(inp)
            for field in self.VLM_CONCAT_FIELDS:
                if field in inp:
                    vlm_fields[field].append(inp.pop(field))
            text_inputs.append(inp)

        # Collect text field keys preserving first-seen order (dict.fromkeys deduplicates while keeping order).
        # This avoids treating VLM fields as text and fixes KeyError on pure-text batches.
        text_keys = list(dict.fromkeys(key for inp in text_inputs for key in inp.keys()))

        result = {}

        def is_mm_position_ids(position_ids):
            if position_ids is None:
                return False
            return position_ids.dim() > 1 and position_ids.shape[0] > 1

        padding_free = self.padding_free or self._any_packing(inputs)
        if padding_free:
            for key in text_keys:
                values = [item[key] for item in text_inputs]
                if key == "attention_mask":
                    # attention_mask is not needed
                    continue
                if key == "position_ids" and is_mm_position_ids(values[0]):
                    # mrope needs to cat the sequence and unsequeeze the middle dim
                    value = torch.cat(values, dim=-1).unsqueeze(1)
                elif isinstance(values[0], torch.Tensor):
                    value = torch.cat(values, dim=0).unsqueeze(0)
                else:
                    value = values
                result[key] = value
            result = InputFeature(**result)
        else:
            for key in text_keys:
                values = [item[key] for item in text_inputs]
                if self.framework == "megatron" and key == "attention_mask":
                    result[key] = None if omit_megatron_attention_mask else self._create_4d_attention_mask(values)
                elif key == "position_ids" and is_mm_position_ids(values[0]):
                    result[key] = InputProcessor._pad_sequence(values, self.padding_map[key], self.padding_side)
                    num_axes = values[0].shape[0]
                    result[key] = result[key].reshape(len(values), num_axes, -1).permute(1, 0, 2).contiguous()
                elif isinstance(values[0], torch.Tensor):
                    concat = False if (key == "routed_experts") else None
                    result[key] = InputProcessor._pad_sequence(
                        values, self.padding_map.get(key, 0), self.padding_side, concat
                    )
                    if result[key].dim() == 1:
                        result[key] = result[key].unsqueeze(0)
                else:
                    result[key] = values
            result = InputFeature(**result)
        for field, values in vlm_fields.items():
            if values:
                _values = []
                for i, value in enumerate(values):
                    if not per_audio_batched:
                        # Plane-masked audio contract: per-sample features are 2-D and get a
                        # trailing singleton; the 1-D mask is expanded to the feature plane. Batch
                        # is folded into dim 0 by the concat below.
                        if (
                            field == "input_features"
                        ):  # [freq_bins, time_steps] -> [freq_bins, time_steps, num_features]
                            assert len(value.shape) == 2
                            value = value.unsqueeze(-1)
                        if field == "input_features_mask":  # [freq_bins,] -> [freq_bins, time_steps]
                            assert len(value.shape) == 1
                            input_features_shape = vlm_fields["input_features"][i].shape
                            assert value.shape[0] == input_features_shape[0]
                            value = value.unsqueeze(1).expand(input_features_shape[:2])
                    # Per-audio-batched contract: `input_features` is already [n, freq, time] and
                    # `feature_attention_mask` is [n, time] (both kept un-squeezed above); the concat
                    # below stacks them on dim 0 into the [sum(n), freq, time] / [sum(n), time]
                    # layout the audio encoder consumes. No reshape here.
                    if value.dim() == 1:
                        # image_thw may be squeezed
                        value = value.unsqueeze(0)
                    _values.append(value)
                result[field] = _values
        return result

    def collate_fn(
        self, inputs: list[InputFeature], micro_batch_size: int | None = None, variable_seq_lengths=False,
        micro_batch_plan: list[list[int]] | None = None, **kwargs
    ) -> list[InputFeature]:
        if len(inputs) == 1 and self.framework != "megatron":
            return inputs
        omit_megatron_attention_mask = (
            self.framework == "megatron" and self._backend_builds_causal_mask(kwargs.get("attention_mask_type"))
        )
        if micro_batch_size is None:
            # normal collate
            outputs = self._collate_macro_batch(inputs, omit_megatron_attention_mask=omit_megatron_attention_mask)
            for key in outputs:
                if key in self.VLM_CONCAT_FIELDS:
                    outputs[key] = torch.cat(outputs[key], dim=0)
            return [outputs]
        padding_free = self.padding_free or self._any_packing(inputs)
        if micro_batch_plan is not None:
            # Token-budget plan (the megatron backend's dynamic batching): the groups carry their
            # own row counts and each pads to its own max length, so every group collates
            # independently -- the same per-micro-batch collate the variable-length path takes.
            outputs = []
            for indices in micro_batch_plan:
                _output = self._collate_macro_batch(
                    [inputs[index] for index in indices], omit_megatron_attention_mask=omit_megatron_attention_mask
                )
                for key in _output:
                    if key in self.VLM_CONCAT_FIELDS:
                        _output[key] = torch.cat(_output[key], dim=0)
                outputs.append(_output)
            return outputs
        if variable_seq_lengths or padding_free:
            # each micro batch has its own packed length
            # A partial batch (fewer rows than micro_batch_size, e.g. a resumed PPO lane after DP
            # padding) still collates into one short micro-batch via the stride loop below, exactly
            # as the fixed-length path does; only an empty lane is invalid (slice_dp guarantees >=1).
            assert len(inputs) > 0
            outputs = []
            for i in range(0, len(inputs), micro_batch_size):
                _output = self._collate_macro_batch(
                    inputs[i : i + micro_batch_size], omit_megatron_attention_mask=omit_megatron_attention_mask
                )
                for key in _output:
                    if key in self.VLM_CONCAT_FIELDS:
                        _output[key] = torch.cat(_output[key], dim=0)
                outputs.append(_output)
            return outputs
        else:
            # each macro batch shares the same length
            res = self._collate_macro_batch(inputs, omit_megatron_attention_mask=omit_megatron_attention_mask)
            keys = list(res.keys())
            outputs = []
            for i in range(0, len(inputs), micro_batch_size):
                end = i + micro_batch_size
                output = {}
                for key in keys:
                    if res[key] is None:
                        output[key] = None
                    elif key == "position_ids" and res[key].dim() > 2:
                        output[key] = res[key][:, i:end, :]
                    elif key in self.VLM_CONCAT_FIELDS:
                        output[key] = torch.cat(res[key][i:end], dim=0)
                    else:
                        output[key] = res[key][i:end]
                outputs.append(output)
            return outputs

    def postprocess_tensor_cp(self, tensor, cu_seqlens=None):
        """All-gather and reconstruct full sequence from a CP load-balanced shard.

        Thin wrapper over :func:`twinkle.utils.torch_utils.gather_cp_load_balanced`
        that resolves the CP group via Megatron's ``parallel_state``. Pass
        ``cu_seqlens`` (full-sequence pre-split boundaries, e.g. from
        ``packed_seq_params.cu_seqlens_q``) for multi-segment packed batches.
        """
        if self.device_mesh.cp_world_size <= 1:
            return tensor
        from megatron.core import parallel_state as mpu

        from twinkle.utils.torch_utils import gather_cp_load_balanced

        return gather_cp_load_balanced(tensor, mpu.get_context_parallel_group(), seq_dim=1, cu_seqlens=cu_seqlens)

    @staticmethod
    def _last_valid_indices(attention_mask: torch.Tensor) -> torch.Tensor:
        """Last valid (non-pad) index per row, direction-agnostic. Ports swift.get_last_valid_indices.

        flip + argmax finds the first 1 from the right, i.e. the last valid token, so left/right/no
        padding all resolve correctly within one batch.
        """
        seq_len = attention_mask.shape[1]
        return seq_len - 1 - torch.fliplr(attention_mask).argmax(dim=1)

    def align_routed_experts(self, inputs: list[InputFeature] | InputFeature, **kwargs) -> list[InputFeature]:
        def align_to(_input):
            routed_experts = _input.get("routed_experts", None)
            input_ids = _input.get("input_ids", None)
            input_seq_len = input_ids.shape[-1] if input_ids is not None else 0
            if routed_experts is None:
                # No reference routing to replay, so a stray mask is meaningless (and would reach the model
                # as an unexpected column) -- drop it.
                _input.pop("replay_mask", None)
                return _input
            # The number of experts in the output can be 1 less than (prompt_length + response_token_count)
            # This gap of 1 is expected
            # For more details, please refer PR https://github.com/vllm-project/vllm/pull/28284
            experts_seq_len = routed_experts.shape[0]
            # Padding routed_experts(seq_len, layer_num, topk) seq_len to match the seq_len of the input_ids
            padding_routed_experts = routed_experts
            padding_len = input_seq_len - experts_seq_len
            if padding_len > 0:
                padding_routed_experts = torch.nn.functional.pad(
                    routed_experts, (0, 0, 0, 0, 0, padding_len), "constant", self.padding_map.get("routed_experts", 0)
                )
            _input["routed_experts"] = padding_routed_experts.unsqueeze(0)

            # The per-token replay_mask rides alongside routed_experts and must stay token-aligned with it:
            # pad it to the SAME input_seq_len, and clamp away every row that has no reference routing -- the
            # sampler's short-by-one tail (PR 28284) plus the CP padding -- so those tokens recompute their
            # routing natively instead of replaying zero-filled expert ids. prepare_inputs already gave the
            # mask a leading batch dim ([1, seq]); restore that shape after the seq-axis pad. Kept as long
            # (0/1) to match routed_experts' int64 through the CP/SP scatter; consumers call ``.bool()``.
            replay_mask = _input.get("replay_mask", None)
            if replay_mask is not None:
                mask = replay_mask.reshape(-1)[:experts_seq_len]
                mask_pad_len = input_seq_len - mask.shape[0]
                if mask_pad_len > 0:
                    mask = torch.nn.functional.pad(
                        mask, (0, mask_pad_len), "constant", self.padding_map.get("replay_mask", 0)
                    )
                _input["replay_mask"] = mask.to(torch.long).unsqueeze(0)

            return _input

        return [align_to(_input) for _input in inputs]
