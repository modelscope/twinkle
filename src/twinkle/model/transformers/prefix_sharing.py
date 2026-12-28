# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from dataclasses import dataclass

_TEXT_MODELS = {'llama', 'qwen2', 'qwen3'}
_VISION_MODELS = {'qwen2_5_vl'}
_VISION_FIELDS = {
    'pixel_values',
    'pixel_values_videos',
    'image_grid_thw',
    'video_grid_thw',
    'mm_token_type_ids',
    'second_per_grid_ts',
}


@dataclass
class SharedPrefixBatch:
    inputs: dict
    restore_indices: torch.Tensor

    def restore_logits(self, logits):
        return logits.flatten(0, 1)[self.restore_indices]

    def selected_logps(self, logits, labels):
        return _selected_logps(logits, self.restore_indices.reshape(-1), labels.reshape(-1)).view_as(labels)


def _selected_logps(logits, rows, labels):
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    element_bytes = 8 if compute_dtype == torch.float64 else 4
    chunk_rows = max(1, (64 << 20) // (logits.shape[-1] * element_bytes))
    return _SharedLogProbs.apply(logits.flatten(0, 1), rows, labels.long(), compute_dtype, chunk_rows)


@dataclass
class SupervisedLogits:
    positions: torch.Tensor
    rows: torch.Tensor
    mask: torch.Tensor
    groups: int

    def logps(self, logits, labels):
        if logits.shape[:2] != (self.groups, self.positions.numel()):
            raise RuntimeError('The model did not honor logits_to_keep for supervised-only scoring')
        selected = _selected_logps(logits, self.rows, labels[self.mask])
        return selected.new_zeros(labels.shape).masked_scatter(self.mask, selected)


def plan_supervised_logits(labels, prefix_batch):
    """Project only positions used by a masked log-probability loss."""
    mask = labels.ne(-100)
    samples, columns = mask.nonzero(as_tuple=True)
    if not columns.numel():
        return None
    physical = prefix_batch.restore_indices[samples, columns]
    # HF applies the same column selection to every packed row.
    groups, width = prefix_batch.inputs['input_ids'].shape
    positions, rows = torch.unique(physical % width, sorted=True, return_inverse=True)
    rows = rows + (physical // width) * positions.numel()
    return SupervisedLogits(positions, rows, mask, groups)


class _SharedLogProbs(torch.autograd.Function):
    """Score logical labels with one vocabulary normalization per physical position."""

    @staticmethod
    def forward(ctx, logits, rows, labels, compute_dtype, chunk_rows):
        normalizers = torch.cat(
            [torch.logsumexp(chunk.to(compute_dtype), dim=-1) for chunk in logits.split(chunk_rows)])
        ctx.save_for_backward(logits, rows, labels)
        ctx.compute_dtype = compute_dtype
        ctx.chunk_rows = chunk_rows
        return logits[rows, labels].to(compute_dtype) - normalizers[rows]

    @staticmethod
    def backward(ctx, upstream):
        logits, rows, labels = ctx.saved_tensors
        upstream = upstream.to(ctx.compute_dtype)
        row_weights = upstream.new_zeros(logits.shape[0]).index_add_(0, rows, upstream)

        vocab = logits.shape[-1]
        targets = rows * vocab + labels
        if logits.shape[0] <= ctx.chunk_rows:
            boundaries = [0, rows.numel()]
            values = upstream
        else:
            offsets = torch.arange(0, logits.shape[0], ctx.chunk_rows, device=rows.device)
            order = rows.argsort()
            boundaries = torch.searchsorted(rows[order], offsets).tolist() + [rows.numel()]
            targets = targets[order]
            values = upstream[order]
        grad_logits = torch.empty_like(logits)
        for i, chunk in enumerate(logits.split(ctx.chunk_rows)):
            start = i * ctx.chunk_rows
            stop = start + len(chunk)
            chunk_grad = torch.softmax(chunk.to(ctx.compute_dtype), dim=-1)
            chunk_grad.mul_(-row_weights[start:stop, None])
            batch_slice = slice(boundaries[i], boundaries[i + 1])
            chunk_grad.view(-1).scatter_add_(0, targets[batch_slice] - start * vocab, values[batch_slice])
            grad_logits[start:stop].copy_(chunk_grad)
        return grad_logits, None, None, None, None


def _pack_adjacent_groups(inputs, tokens, positions, valid):
    """Put each adjacent group in a separate SDPA batch row, preserving sample order."""
    batch, width = tokens.shape
    matches = (tokens[1:] == tokens[:-1]) & (positions[1:] == positions[:-1]) & valid[1:] & valid[:-1]
    lengths = matches.long().cumprod(dim=1).sum(dim=1).tolist()
    # A pair sharing less than this already costs more attention work than two ordinary rows.
    groups = []
    start, common = 0, width
    for index, length in enumerate(lengths, 1):
        if (2 * width - length)**2 > 2 * width**2:
            groups.append((start, index, common))
            start, common = index, width
        else:
            common = min(common, length)
    groups.append((start, batch, common))
    if len(groups) in (1, batch):
        return None
    size = max(prefix + (end - first) * (width - prefix) for first, end, prefix in groups)
    if len(groups) * size**2 > min(batch * width**2, 64 * 1024**2):
        return None

    device = tokens.device
    physical = torch.arange(size, device=device)
    columns = torch.arange(width, device=device)
    sources, restores, branches, present = [], [], [], []
    for group, (first, end, prefix) in enumerate(groups):
        suffix = width - prefix
        branch = (physical - prefix) // max(1, suffix)
        live = physical < prefix + (end - first) * suffix
        source = first * width + physical + branch.clamp_min(0) * prefix
        sources.append(source.masked_fill(~live, first * width))
        present.append(live)
        branches.append(branch)
        offsets = torch.arange(end - first, device=device)[:, None] * suffix
        restores.append(group * size + columns + offsets * (columns >= prefix))

    source = torch.stack(sources)
    branch = torch.stack(branches)
    keys = torch.stack(present) & valid.flatten()[source]
    visible = (branch[:, None, :] < 0) | (branch[:, :, None] == branch[:, None, :])
    visible &= keys[:, None, :]
    visible &= physical[:, None] >= physical[None, :]
    packed = dict(
        inputs,
        input_ids=tokens.flatten()[source],
        position_ids=positions.flatten()[source],
        attention_mask=visible[:, None],
        use_cache=False)
    return SharedPrefixBatch(packed, torch.cat(restores))


def pack_shared_prefix(inputs, config, *, shared_gdn=False, varlen=False):
    """Pack common prefixes and isolated causal branches."""
    model_type = config.model_type
    vision = model_type in _VISION_MODELS
    if model_type not in _TEXT_MODELS and not vision and not shared_gdn:
        return None
    text = config.get_text_config()
    supported_layers = {'full_attention', 'linear_attention'} if shared_gdn else {'full_attention'}
    backend = 'flash_attention_2' if varlen else 'sdpa'
    if (varlen and vision) or text._attn_implementation != backend:
        return None
    if (getattr(text, 'sliding_window', None) is not None
            or any(layer not in supported_layers
                   for layer in (getattr(text, 'layer_types', None) or ())) or getattr(text, 'attention_dropout', 0)
            or getattr(config, 'output_attentions', False) or getattr(config, 'output_hidden_states', False)):
        return None
    allowed = {'input_ids', 'attention_mask', 'position_ids'}
    if vision:
        allowed |= _VISION_FIELDS
    elif shared_gdn:
        # Qwen3.5's multimodal processor can emit this field for text-only inputs.
        allowed.add('mm_token_type_ids')
    if any(value is not None and key not in allowed for key, value in inputs.items()):
        return None

    tokens = inputs.get('input_ids')
    if tokens is None or tokens.ndim != 2 or min(tokens.shape) < 2:
        return None
    batch, width = tokens.shape
    positions = inputs.get('position_ids')
    if positions is None:
        # The vision decoder must retain positions computed with each row's media.
        if vision:
            return None
        positions = torch.arange(width, device=tokens.device).expand(batch, -1)
    if positions.shape[-2:] != tokens.shape or positions.ndim not in ((2, 3) if vision or shared_gdn else (2, )):
        return None
    if positions.ndim == 3 and positions.shape[0] not in (3, 4):
        return None
    valid = inputs.get('attention_mask')
    if valid is None:
        valid = torch.ones_like(tokens, dtype=torch.bool)
    elif valid.shape == tokens.shape:
        valid = valid.bool()
    else:
        return None
    if not valid[:, 0].all().item() or (valid[:, 1:] & ~valid[:, :-1]).any().item():
        return None
    text_positions = positions if positions.ndim == 2 else positions[0] if positions.shape[0] == 4 else None
    if text_positions is not None and ((text_positions.diff(dim=-1) != 1) & valid[:, 1:]).any().item():
        return None

    eligible = (tokens == tokens[:1]) & valid
    same_positions = positions == positions[..., :1, :]
    eligible &= same_positions if positions.ndim == 2 else same_positions.all(dim=0)
    media_types = inputs.get('mm_token_type_ids')
    if media_types is not None:
        if media_types.shape != tokens.shape:
            return None
        if shared_gdn and (media_types != 0).any().item():
            return None
        eligible &= media_types == 0
    if shared_gdn:
        for field in ('image_token_id', 'video_token_id'):
            marker = getattr(config, field, None)
            if marker is not None and ((tokens == marker) & valid).any().item():
                return None
    if vision:
        for field in ('vision_start_token_id', 'image_token_id', 'video_token_id'):
            marker = getattr(config, field, None)
            if marker is not None:
                eligible &= tokens != marker
    if varlen:
        from .prefix_varlen import pack_varlen
        return pack_varlen(inputs, tokens, positions, valid)
    prefix = int(eligible.all(dim=0).long().cumprod(dim=0).sum().item())
    if shared_gdn:
        # Keep the original Torch GDN recurrence chunk boundaries.
        prefix -= prefix % 64
    suffix = width - prefix
    packed_width = prefix + batch * suffix
    # SDPA consumes a dense mask here. Avoid larger attention domains and cap mask allocation.
    if prefix == 0 or packed_width**2 > min(batch * width**2, 64 * 1024**2):
        if not vision and not shared_gdn and batch > 2:
            return _pack_adjacent_groups(inputs, tokens, positions, valid)
        return None

    original_positions = torch.arange(width, device=tokens.device)
    physical = torch.arange(packed_width, device=tokens.device)
    common = physical < prefix
    branch = (physical - prefix) // max(suffix, 1)
    restore = original_positions.expand(batch, -1) + (
        torch.arange(batch, device=tokens.device)[:, None] * suffix * (original_positions >= prefix))

    def pack(tensor):
        tail = tensor[..., prefix:].flatten(-2)
        return torch.cat((tensor[..., 0, :prefix], tail), dim=-1).unsqueeze(-2)

    causal = physical[:, None] >= physical[None, :]
    visible = causal & (common[None, :] | (branch[:, None] == branch[None, :]))
    visible &= pack(valid)
    packed = dict(
        inputs,
        input_ids=pack(tokens),
        position_ids=pack(positions),
        attention_mask=visible[None, None],
        use_cache=False)
    if shared_gdn:
        packed['twinkle_shared_prefix_layout'] = (prefix, batch)
    if media_types is not None:
        packed['mm_token_type_ids'] = pack(media_types)
    return SharedPrefixBatch(packed, restore)
