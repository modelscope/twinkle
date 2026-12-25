# Copyright (c) ModelScope Contributors. All rights reserved.
"""One level of shared trunks, followed by nonempty branches in sample order."""
import numpy as np
import torch
from dataclasses import dataclass, field
from functools import wraps
from itertools import accumulate
from types import SimpleNamespace


@dataclass
class PrefixLayout:
    trunks: list
    branches: list
    parents: torch.Tensor
    kv: torch.Tensor
    q_ends: tuple
    k_ends: tuple
    cu_trunks: torch.Tensor
    cu_branches: torch.Tensor
    # FSDP rebuilds dataclasses and sets during input casting. Keep one tracker per forward.
    _tracker: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(seen=set()))
    mask: object = None
    convolution: dict = field(default_factory=dict)

    @property
    def seen(self):
        return self._tracker.seen

    def verify(self, text):
        types = getattr(text, 'layer_types', None) or ['full_attention'] * text.num_hidden_layers
        for kind in ('full_attention', 'linear_attention'):
            if sum(tag == kind for tag, _ in self.seen) != types.count(kind):
                raise RuntimeError(f'Shared prefix layout did not reach all {kind} layers')

    def conv_indices(self, left):
        """Prepend zeros or the parent's trailing raw QKV to each segment."""
        if left not in self.convolution:
            ends = self.q_ends
            starts = (0, *ends[:-1])
            device = self.kv.device
            history = torch.arange(-left, 0, device=device)
            lengths = torch.tensor(self.trunks, device=device)
            before = torch.tensor(starts[:len(self.trunks)], device=device)
            tail = lengths[:, None] + history
            tail = torch.where(tail >= 0, before[:, None] + tail, ends[-1])
            pads = torch.full_like(tail, ends[-1])
            heads = torch.cat((pads, tail.index_select(0, self.parents)))
            # Scatter headers and body indices into a single stream for depthwise conv.
            offsets = np.repeat(np.arange(1, len(ends) + 1), self.trunks + self.branches)
            body = torch.as_tensor(np.arange(ends[-1]) + offsets * left, device=device)
            headers = torch.tensor(starts, device=device) + torch.arange(len(ends), device=device) * left
            headers = headers[:, None] + torch.arange(left, device=device)
            source = body.new_empty(ends[-1] + heads.numel())
            source[headers] = heads
            source[body] = torch.arange(ends[-1], device=device)
            self.convolution[left] = source, body
        return self.convolution[left]


def segment_indices(lengths, matches, width):
    """Choose disjoint adjacent groups. A deeper fork starts a new group."""
    groups = []
    first = 0
    while first < len(lengths):
        end = first + 1
        prefix = lengths[first]
        while end < len(lengths):
            common = min(prefix, matches[end - 1])
            following = matches[end] if end < len(matches) else 0
            # Do not consume the first member of a much stronger adjacent pair.
            if not common or following > common * 2 or (end - first) * common <= (end - first - 1) * prefix:
                break
            prefix = common
            end += 1
        groups.append((first, end, prefix))
        first = end
    if len(groups) == len(lengths):
        return None

    trunks = [p for _, _, p in groups]
    sources, branches, parents, keys = [], [], [], []
    restore = np.zeros((len(lengths), width), dtype=np.int64)
    offset, cursor = 0, sum(trunks)
    for group, (start, stop, prefix) in enumerate(groups):
        sources.append(np.arange(start * width, start * width + prefix))
        restore[start:stop, :prefix] = np.arange(offset, offset + prefix)
        for row in range(start, stop):
            length = lengths[row]
            if length == prefix:
                continue
            branches.append(length - prefix)
            parents.append(group)
            restore[row, prefix:length] = np.arange(cursor, cursor + length - prefix)
            keys.append(restore[row, :length])
            cursor += length - prefix
        offset += prefix
    sources.extend(
        np.arange(row * width + p, row * width + lengths[row]) for start, stop, p in groups
        for row in range(start, stop) if lengths[row] > p)
    return (np.concatenate(sources), restore, np.concatenate([np.arange(offset), *keys]), trunks, branches, parents)


def pack_varlen(inputs, tokens, positions, valid):
    from .prefix_sharing import SharedPrefixBatch

    same = positions[..., 1:, :] == positions[..., :-1, :]
    same = same.all(dim=0) if positions.ndim == 3 else same
    same = same & (tokens[1:] == tokens[:-1]) & valid[1:] & valid[:-1]
    plan = segment_indices(valid.long().sum(1).tolist(), same.long().cumprod(1).sum(1).tolist(), tokens.size(1))
    if plan is None:
        return None
    source, restore, kv, trunks, branches, parents = plan

    def tensor(x, dtype=torch.long):
        return torch.as_tensor(x, device=tokens.device, dtype=dtype)

    def cu(lengths):
        return tensor([0, *accumulate(lengths)], torch.int32)

    q = trunks + branches
    k = trunks + [n + trunks[parent] for n, parent in zip(branches, parents)]
    layout = PrefixLayout(trunks, branches, tensor(parents), tensor(kv), tuple(accumulate(q)), tuple(accumulate(k)),
                          cu(trunks), cu(branches))
    source = tensor(source)

    def pack(x):
        return x.flatten(-2).index_select(-1, source).unsqueeze(-2)

    packed = dict(
        inputs,
        input_ids=pack(tokens),
        position_ids=pack(positions),
        attention_mask=None,
        twinkle_shared_prefix_layout=layout,
        use_cache=False)
    if inputs.get('mm_token_type_ids') is not None:
        packed['mm_token_type_ids'] = pack(inputs['mm_token_type_ids'])
    return SharedPrefixBatch(packed, tensor(restore))


def prefix_attention(module, query, key, value, layout, scaling):
    """HF supplies post-RoPE BHSD tensors. TND uses cumulative ends without a leading zero."""
    import torch_npu

    if query.dtype != torch.bfloat16 or query.shape[0] != 1 or query.shape[2] != layout.q_ends[-1]:
        raise RuntimeError('Unexpected shared-prefix attention shape')
    layout.seen.add(('full_attention', id(module)))
    q = query[0].transpose(0, 1).contiguous()
    k, v = (x[0].transpose(0, 1).index_select(0, layout.kv) for x in (key, value))
    if layout.mask is None:
        layout.mask = torch.ones(2048, 2048, dtype=torch.bool, device=q.device).triu(1)
    output = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        q.size(1),
        'TND',
        atten_mask=layout.mask,
        scale=scaling if scaling is not None else q.size(-1)**-0.5,
        keep_prob=1.,
        sparse_mode=3,
        actual_seq_qlen=layout.q_ends,
        actual_seq_kvlen=layout.k_ends)[0]
    return output.unsqueeze(0), None


def install_prefix_attention():
    """Keep the wrapper available for checkpoint recomputation. Only explicit layouts opt in."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    original = ALL_ATTENTION_FUNCTIONS['flash_attention_2']
    if getattr(original, '_twinkle_prefix', False):
        return

    @wraps(original)
    def attention(module, query, key, value, *args, **kwargs):
        layout = kwargs.get('twinkle_shared_prefix_layout')
        if not isinstance(layout, PrefixLayout):
            return original(module, query, key, value, *args, **kwargs)
        return prefix_attention(module, query, key, value, layout, kwargs.get('scaling'))

    attention._twinkle_prefix = True
    ALL_ATTENTION_FUNCTIONS['flash_attention_2'] = attention
