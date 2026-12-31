# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
import torch.distributed as dist
import torch.nn.functional as F
from functools import cache
from typing import Optional, Tuple

from twinkle.utils import get_logger

logger = get_logger()


class RingComm:

    def __init__(self, process_group: dist.ProcessGroup):
        self._process_group = process_group
        self._ops = []
        self.rank = dist.get_rank(self._process_group)
        self.world_size = dist.get_world_size(self._process_group)
        self._reqs = None

        self.send_rank = dist.get_global_rank(self._process_group, (self.rank + 1) % self.world_size)
        self.recv_rank = dist.get_global_rank(self._process_group, (self.rank - 1) % self.world_size)

    def send_recv(self, to_send: torch.Tensor, recv_tensor: Optional[torch.Tensor] = None) -> torch.Tensor:
        if recv_tensor is None:
            res = torch.empty_like(to_send)
        else:
            res = recv_tensor

        send_op = dist.P2POp(dist.isend, to_send, self.send_rank, group=self._process_group)
        recv_op = dist.P2POp(dist.irecv, res, self.recv_rank, group=self._process_group)
        self._ops.append(send_op)
        self._ops.append(recv_op)
        return res

    def commit(self):
        if self._reqs is not None:
            raise RuntimeError('commit called twice')
        self._reqs = dist.batch_isend_irecv(self._ops)

    def wait(self):
        if self._reqs is None:
            raise RuntimeError('wait called before commit')
        for req in self._reqs:
            req.wait()
        self._reqs = None
        self._ops = []

    def send_recv_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_buffer: Optional[torch.Tensor] = None,
        v_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        next_k, next_v = self.send_recv(k, k_buffer), self.send_recv(v, v_buffer)
        self.commit()
        return next_k, next_v


def get_half_index(cu_seqlens, *, front: bool):
    """The rows of the local block that belong to the front (or back) half of every sequence.

    Every sequence is cut into two equal halves per rank, so an odd length has no such cut: refuse
    it here, once per call, instead of letting the half-block helpers fail on a shape mismatch deep
    inside the ring. Reading cu_seqlens once also keeps the per-sequence bounds on the host.
    """
    cu = cu_seqlens.tolist()
    lengths = [end - start for start, end in zip(cu[:-1], cu[1:])]
    if any(length % 2 for length in lengths):
        raise ValueError('zigzag ring attention needs every sequence of the pack to have an even length after '
                         f'the context-parallel split; got lengths {lengths}. Pad each sequence to a multiple '
                         'of 2 * context_parallel_size.')
    if len(cu) == 2:
        mid = cu[-1] // 2
        return slice(None, mid) if front else slice(mid, None)

    index = torch.zeros(cu[-1], dtype=torch.bool)
    for start, length in zip(cu[:-1], lengths):
        half = length // 2
        lo, hi = (start, start + half) if front else (start + half, start + length)
        index[lo:hi] = True
    return index


def get_half_lse(lse, cu_seqlens, *, front: bool):
    """The lse rows of one zigzag half-block: ``[num_heads, seqlen / 2]``."""
    # Vector index construction has fixed overhead; use it only for sufficiently packed inputs.
    if cu_seqlens.numel() >= 9:
        cu_seqlens = cu_seqlens.to(device=lse.device, dtype=torch.long)
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        half_lengths = lengths // 2
        half_total_len = lse.shape[1] // 2
        source_starts = cu_seqlens[:-1] if front else cu_seqlens[:-1] + half_lengths
        destination_starts = cu_seqlens[:-1] // 2
        source_indices = torch.repeat_interleave(source_starts, half_lengths, output_size=half_total_len)
        destination_indices = torch.repeat_interleave(destination_starts, half_lengths, output_size=half_total_len)
        source_indices = source_indices + torch.arange(half_total_len, device=lse.device) - destination_indices
        return lse.index_select(1, source_indices)

    new_lse = torch.empty(
        (lse.shape[0], lse.shape[1] // 2),
        dtype=lse.dtype,
        device=lse.device,
    )
    for i in range(len(cu_seqlens) - 1):
        start, end = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
        new_start, new_end = start // 2, end // 2
        if front:
            end -= (end - start) // 2
        else:
            start += (end - start) // 2
        new_lse[:, new_start:new_end] = lse[:, start:end]
    return new_lse


# TorchScript is unavailable on newer PyTorch versions. Keep the compiled
# helper on versions that still expose it, and let compilation errors surface.
_jit_script = getattr(getattr(torch, 'jit', None), 'script', None)
if _jit_script is not None:
    get_half_lse = _jit_script(get_half_lse)


def update_out_and_lse(out, lse, block_out, block_lse):
    if out is None:
        out = block_out.to(torch.float32)
        lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)
        sig_diff = None
    else:
        block_out = block_out.to(torch.float32)
        block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

        diff = block_lse - lse
        sig_diff = torch.sigmoid(diff)

        out = out - sig_diff * (out - block_out)
        lse = lse - F.logsigmoid(lse - block_lse)
    return out, lse, sig_diff


@cache
def _get_default_args(func):
    spec = inspect.getfullargspec(func)
    defaults = spec.defaults if spec.defaults is not None else ()
    padded_defaults = (None, ) * (len(spec.args) - len(defaults)) + defaults
    args = dict(zip(spec.args, padded_defaults))
    if 'softcap' in args:
        args['softcap'] = 0.0
    return args


def get_default_args(func):
    if inspect.isfunction(func):
        return _get_default_args(func)
    return _get_default_args(func._init_fn)


def squeeze_batch(*tensors):
    squeezed = []
    for sub in tensors:
        if sub.shape[0] == 1:
            squeezed.append(sub.squeeze(0))
        else:
            squeezed.append(sub)
    return tuple(squeezed)


def _resolve_backend(backend):
    """Return ('fa2'|'fa3', forward_op, backward_op) for a flash-attention implementation name.

    fa2 exposes dedicated varlen internals; fa3 (hopper, module `flash_attn_interface`) has a single
    unified op that goes varlen when `cu_seqlens_*` are passed, returns `(out, lse, out_accum,
    lse_accum)`, and computes gradients by mutating the dq/dk/dv buffers it is given.
    """
    if backend == 'flash_attention_3':
        from flash_attn_interface import _flash_attn_backward, _flash_attn_forward
        logger.info_once('[zigzag ring] attention backend: flash_attention_3 '
                         '(flash_attn_interface unified op, gradients via dq/dk/dv buffer mutation)')
        return 'fa3', _flash_attn_forward, _flash_attn_backward
    from flash_attn.flash_attn_interface import _flash_attn_varlen_backward, _flash_attn_varlen_forward
    logger.info_once(f'[zigzag ring] attention backend: {backend} (flash_attn varlen internals)')
    return 'fa2', _flash_attn_varlen_forward, _flash_attn_varlen_backward


def padding(tensor, padding_value, half_index):
    """Scatter one zigzag half-block (``[seqlen / 2, *]``) back to its rows of the full local block,
    filling the other half with ``padding_value``. ``half_index`` selects the rows of ``tensor``:
    a slice for a single sequence, otherwise the bool mask from ``get_half_index``."""
    if isinstance(half_index, slice):
        out = torch.full(
            (tensor.shape[0] * 2, *tensor.shape[1:]),
            padding_value,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        out[half_index] = tensor
        return out
    if half_index.device != tensor.device:
        half_index = half_index.to(device=tensor.device)
    out = torch.full(
        (half_index.shape[0], *tensor.shape[1:]),
        padding_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    # ``out`` carries no gradient history, so the masked assignment records the scatter for autograd.
    out[half_index] = tensor
    return out


def _half_seq_params(seqlen_q, seqlen_kv, cu_seqlens, max_seqlen, block_seq_len):
    """Halve cu_seqlens/max_seqlen for q/kv that only cover one zigzag half-block."""
    half_cu_seqlens = cu_seqlens // 2
    half_max_seqlen = max_seqlen // 2
    cu_seqlens_q = half_cu_seqlens if seqlen_q == block_seq_len else cu_seqlens
    max_seqlen_q = half_max_seqlen if seqlen_q == block_seq_len else max_seqlen
    cu_seqlens_kv = half_cu_seqlens if seqlen_kv == block_seq_len else cu_seqlens
    max_seqlen_kv = half_max_seqlen if seqlen_kv == block_seq_len else max_seqlen
    return cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv


def _fa3_varlen_forward(fwd_op, q, k, v, causal, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv, dropout_p,
                        softmax_scale, alibi_slopes, window_size):
    # fa3 has no dropout / alibi support; lse is always returned.
    assert dropout_p == 0, 'flash_attention_3 does not support dropout'
    assert alibi_slopes is None, 'flash_attention_3 does not support alibi_slopes'
    outputs = fwd_op(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_kv,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
    )
    # (out, softmax_lse, out_accum, softmax_lse_accum); lse must match fa2's varlen layout
    # (nheads, total_q) since update_out_and_lse transposes it.
    block_out, block_lse = outputs[0], outputs[1]
    assert block_lse.shape == (q.shape[1], q.shape[0]), (
        f'unexpected fa3 varlen lse layout {tuple(block_lse.shape)}; update_out_and_lse assumes '
        f'(nheads, total_q) like fa2')
    return block_out, block_lse


def _fa2_varlen_forward(fwd_op, q, k, v, causal, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv, dropout_p,
                        softmax_scale, alibi_slopes, window_size):
    # Seed params from the installed fa2 version's signature defaults to tolerate signature drift
    # across flash-attn 2.x releases (window_size forms, extra knobs left at their defaults).
    params = get_default_args(fwd_op).copy()
    params.update({
        'q': q,
        'k': k,
        'v': v,
        'cu_seqlens_q': cu_seqlens_q,
        'cu_seqlens_k': cu_seqlens_kv,
        'max_seqlen_q': max_seqlen_q,
        'max_seqlen_k': max_seqlen_kv,
        'dropout_p': dropout_p,
        'softmax_scale': softmax_scale,
        'causal': causal,
        'alibi_slopes': alibi_slopes,
        'return_softmax': dropout_p > 0,
    })
    if 'window_size' in params:
        params.update({'window_size': window_size})
    else:
        params.update({
            'window_size_left': window_size[0],
            'window_size_right': window_size[1],
        })
    assert k.shape[0] == cu_seqlens_kv[-1]
    assert q.shape[0] == cu_seqlens_q[-1]
    assert max_seqlen_q == (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()
    assert max_seqlen_kv == (cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]).max().item()
    outputs = fwd_op(**params)
    if len(outputs) == 8:
        block_out, _, _, _, _, block_lse, _, _ = outputs
    else:
        assert len(outputs) == 4
        block_out, block_lse, _, _ = outputs
    return block_out, block_lse


def forward(
    q,
    k,
    v,
    causal,
    cu_seqlens,
    max_seqlen,
    block_seq_len,
    dropout_p,
    softmax_scale,
    alibi_slopes,
    window_size,
    backend='flash_attention_2',
):
    cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = _half_seq_params(q.shape[0], k.shape[0], cu_seqlens,
                                                                                max_seqlen, block_seq_len)
    kind, fwd_op, _ = _resolve_backend(backend)
    fwd_fn = _fa3_varlen_forward if kind == 'fa3' else _fa2_varlen_forward
    return fwd_fn(fwd_op, q, k, v, causal, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv, dropout_p,
                  softmax_scale, alibi_slopes, window_size)


def _fa3_varlen_backward(bwd_op, dout, q, k, v, out, softmax_lse, causal, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q,
                         max_seqlen_kv, dq_buffer, dk_buffer, dv_buffer, dropout_p, softmax_scale, alibi_slopes,
                         deterministic, window_size):
    assert dropout_p == 0, 'flash_attention_3 does not support dropout'
    assert alibi_slopes is None, 'flash_attention_3 does not support alibi_slopes'
    assert softmax_lse.shape[1] == q.shape[0]
    # fa3's backward mutates the dq/dk/dv it is given; zero the slices first in case the
    # kernel accumulates instead of overwriting (fa2's varlen backward overwrites).
    bwd_op(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_kv,
        dq=dq_buffer[:q.shape[0]].zero_(),
        dk=dk_buffer[:k.shape[0]].zero_(),
        dv=dv_buffer[:k.shape[0]].zero_(),
        softmax_scale=softmax_scale,
        is_causal=causal,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        deterministic=deterministic,
    )


def _fa2_varlen_backward(bwd_op, dout, q, k, v, out, softmax_lse, causal, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q,
                         max_seqlen_kv, dq_buffer, dk_buffer, dv_buffer, dropout_p, softmax_scale, alibi_slopes,
                         deterministic, window_size):
    # Same defaults-seeding trick as _fa2_varlen_forward for 2.x signature drift.
    params = get_default_args(bwd_op).copy()
    params.update({
        'dout': dout,
        'q': q,
        'k': k,
        'v': v,
        'out': out,
        'softmax_lse': softmax_lse,
        'dq': dq_buffer[:q.shape[0]],
        'dk': dk_buffer[:k.shape[0]],
        'dv': dv_buffer[:k.shape[0]],
        'cu_seqlens_q': cu_seqlens_q,
        'cu_seqlens_k': cu_seqlens_kv,
        'max_seqlen_q': max_seqlen_q,
        'max_seqlen_k': max_seqlen_kv,
        'dropout_p': dropout_p,
        'softmax_scale': softmax_scale,
        'causal': causal,
        'alibi_slopes': alibi_slopes,
        'deterministic': deterministic,
    })
    assert dout.shape[0] == q.shape[0]
    assert dout.shape[0] == out.shape[0]
    assert softmax_lse.shape[1] == q.shape[0]
    assert k.shape[0] == cu_seqlens_kv[-1]
    assert q.shape[0] == cu_seqlens_q[-1]
    assert max_seqlen_q == (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()
    assert max_seqlen_kv == (cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]).max().item()
    if 'window_size' in params:
        params.update({'window_size': window_size})
    else:
        params.update({
            'window_size_left': window_size[0],
            'window_size_right': window_size[1],
        })
    bwd_op(**params)


def backward(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    causal,
    cu_seqlens,
    max_seqlen,
    block_seq_len,
    dq_buffer,
    dk_buffer,
    dv_buffer,
    dropout_p,
    softmax_scale,
    alibi_slopes,
    deterministic,
    window_size,
    backend='flash_attention_2',
):
    cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = _half_seq_params(q.shape[0], k.shape[0], cu_seqlens,
                                                                                max_seqlen, block_seq_len)
    kind, _, bwd_op = _resolve_backend(backend)
    bwd_fn = _fa3_varlen_backward if kind == 'fa3' else _fa2_varlen_backward
    bwd_fn(bwd_op, dout, q, k, v, out, softmax_lse, causal, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv,
           dq_buffer, dk_buffer, dv_buffer, dropout_p, softmax_scale, alibi_slopes, deterministic, window_size)


def lse_grad(out, lse, block_out, block_lse, sig, grad_out, grad_lse):
    grad_out_input = grad_out * (1 - sig)
    grad_block_out = grad_out * sig
    d_new_out_d_lse = (out - block_out) * (sig * (1 - sig))
    grad_lse_input = (grad_out * d_new_out_d_lse).sum(dim=-1, keepdim=True)
    grad_lse_input_final = grad_lse_input + grad_lse * torch.sigmoid(lse - block_lse)
    grad_block_lse = -grad_lse_input_final + grad_lse
    return grad_out_input, grad_lse_input_final, grad_block_out, grad_block_lse


def zigzag_ring_flash_attn_varlen_forward(
        process_group,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens,
        max_seqlen,
        half_index0,
        half_index1,
        softmax_scale,
        dropout_p=0,
        causal=True,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        backend='flash_attention_2',
):
    assert causal, 'zigzag ring is meaningless for causal=False'
    comm = RingComm(process_group)
    q, k, v = squeeze_batch(q, k, v)
    q1 = q[half_index1]
    cu_seqlens = cu_seqlens // comm.world_size
    max_seqlen = max_seqlen // comm.world_size
    block_seq_len = q.shape[0] // 2
    out = None
    lse = None
    next_k, next_v = None, None

    for step in range(comm.world_size):
        if step + 1 != comm.world_size:
            next_k, next_v = comm.send_recv_kv(k, v)
        if step == 0:
            block_out, block_lse = forward(q, k, v, True, cu_seqlens, max_seqlen, block_seq_len, dropout_p,
                                           softmax_scale, alibi_slopes, window_size, backend)
            out, lse, _ = update_out_and_lse(out, lse, block_out, block_lse)
        elif step <= comm.rank:
            k0 = k[half_index0]
            v0 = v[half_index0]
            block_out, block_lse = forward(q, k0, v0, False, cu_seqlens, max_seqlen, block_seq_len, dropout_p,
                                           softmax_scale, alibi_slopes, window_size, backend)
            out, lse, _ = update_out_and_lse(out, lse, block_out, block_lse)
        else:
            block_out, block_lse = forward(q1, k, v, False, cu_seqlens, max_seqlen, block_seq_len, dropout_p,
                                           softmax_scale, alibi_slopes, window_size, backend)
            out[half_index1], lse[half_index1], _ = update_out_and_lse(out[half_index1], lse[half_index1], block_out,
                                                                       block_lse)

        if step + 1 != comm.world_size:
            comm.wait()
            k, v = next_k, next_v

    out = out.to(q.dtype)
    lse = lse.squeeze(dim=-1).transpose(0, 1)
    return out.unsqueeze(0), lse.unsqueeze(0)


def zigzag_ring_flash_attn_varlen_backward(
        process_group,
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens,
        max_seqlen,
        half_index0,
        half_index1,
        softmax_scale,
        dropout_p=0,
        causal=True,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        backend='flash_attention_2',
):
    assert causal, 'zigzag ring is meaningless for causal=False'
    kv_comm = RingComm(process_group)
    d_kv_comm = RingComm(process_group)
    dk_comm_buffer = dv_comm_buffer = None
    dq = dk = dv = None
    next_dk = next_dv = None
    next_k = next_v = None

    dout, q, k, v, out, softmax_lse = squeeze_batch(dout, q, k, v, out, softmax_lse)
    q1 = q[half_index1]
    cu_seqlens = cu_seqlens // kv_comm.world_size
    max_seqlen = max_seqlen // kv_comm.world_size
    block_seq_len = q.shape[0] // 2

    dq_buffer = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk_buffer = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    dv_buffer = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    origin_q, origin_k, origin_v = q, k, v

    out_lse = []
    fout = None
    flse = None
    for step in range(kv_comm.world_size):
        if step + 1 != kv_comm.world_size:
            next_k, next_v = kv_comm.send_recv_kv(k, v)

        if step == 0:
            block_out, block_lse = forward(q, k, v, True, cu_seqlens, max_seqlen, block_seq_len, dropout_p,
                                           softmax_scale, alibi_slopes, window_size, backend)
            fout, flse, sig_diff = update_out_and_lse(fout, flse, block_out, block_lse)
        elif step <= kv_comm.rank:
            k0 = k[half_index0]
            v0 = v[half_index0]
            block_out, block_lse = forward(q, k0, v0, False, cu_seqlens, max_seqlen, block_seq_len, dropout_p,
                                           softmax_scale, alibi_slopes, window_size, backend)
            fout, flse, sig_diff = update_out_and_lse(fout, flse, block_out, block_lse)
        else:
            block_out, block_lse = forward(q1, k, v, False, cu_seqlens, max_seqlen, block_seq_len, dropout_p,
                                           softmax_scale, alibi_slopes, window_size, backend)
            fout[half_index1], flse[half_index1], sig_diff = update_out_and_lse(fout[half_index1], flse[half_index1],
                                                                                block_out, block_lse)

        block_lse = block_lse.transpose(0, 1).unsqueeze(-1)
        if step > kv_comm.rank:
            block_out = padding(block_out, 0, half_index1)
            block_lse = padding(block_lse, -1e5, half_index1)
            sig_diff = padding(sig_diff, 0, half_index1)

        out_lse.append((fout, flse, block_out, block_lse, sig_diff))

        if step + 1 != kv_comm.world_size:
            kv_comm.wait()
            k, v = next_k, next_v

    current_dout = dout
    current_dlse = torch.zeros_like(softmax_lse.transpose(0, 1).unsqueeze(-1))
    block_gradients = {}

    for i in reversed(range(len(out_lse))):
        if i == 0:
            continue
        stored_out, stored_lse, stored_block_out, stored_block_lse, stored_sig = out_lse[i]
        grad_out_input, grad_lse_input, grad_block_out, grad_block_lse = lse_grad(
            stored_out,
            stored_lse,
            stored_block_out,
            stored_block_lse,
            stored_sig,
            current_dout,
            current_dlse,
        )
        current_dout = grad_out_input
        current_dlse = grad_lse_input
        block_gradients[i] = {'grad_block_out': grad_block_out, 'grad_block_lse': grad_block_lse}

    q, k, v = origin_q, origin_k, origin_v

    for step in range(kv_comm.world_size):
        _, _, block_out, block_lse, _ = out_lse[step]
        if block_out.isnan().any() or block_lse.isnan().any():
            raise RuntimeError('NaN detected in ring attention backward recompute.')
        block_lse = block_lse.transpose(0, 1).squeeze(2)

        if step + 1 != kv_comm.world_size:
            next_k, next_v = kv_comm.send_recv_kv(k, v)

        if step == 0:
            block_dout = current_dout
        else:
            block_dout = block_gradients[step]['grad_block_out']

        if block_dout.isnan().any():
            raise RuntimeError('NaN detected in ring attention dout.')

        if step == 0:
            backward(
                block_dout.to(dout.dtype), q, k, v, block_out, block_lse, True, cu_seqlens, max_seqlen, block_seq_len,
                dq_buffer, dk_buffer, dv_buffer, dropout_p, softmax_scale, alibi_slopes, deterministic, window_size,
                backend)
            dq = dq_buffer.to(torch.float32)
            dk = dk_buffer.to(torch.float32)
            dv = dv_buffer.to(torch.float32)
            if dq.isnan().any() or dk.isnan().any() or dv.isnan().any():
                raise RuntimeError('NaN detected in ring attention gradients.')
        else:
            if step <= kv_comm.rank:
                k0 = k[half_index0]
                v0 = v[half_index0]
                backward(
                    block_dout.to(dout.dtype), q, k0, v0, block_out, block_lse, False, cu_seqlens, max_seqlen,
                    block_seq_len, dq_buffer, dk_buffer, dv_buffer, dropout_p, softmax_scale, alibi_slopes,
                    deterministic, window_size, backend)
                dq += dq_buffer
            else:
                backward(block_dout[half_index1].to(dout.dtype), q1, k, v, block_out[half_index1],
                         get_half_lse(block_lse, cu_seqlens,
                                      front=False), False, cu_seqlens, max_seqlen, block_seq_len, dq_buffer, dk_buffer,
                         dv_buffer, dropout_p, softmax_scale, alibi_slopes, deterministic, window_size, backend)
                dq[half_index1] += dq_buffer[:block_seq_len]

            d_kv_comm.wait()
            dk_comm_buffer = torch.empty_like(dk)
            dv_comm_buffer = torch.empty_like(dv)
            dk_comm_buffer.copy_(dk)
            dv_comm_buffer.copy_(dv)
            dk, dv = next_dk, next_dv

            if step <= kv_comm.rank:
                dk[half_index0] += dk_buffer[:block_seq_len]
                dv[half_index0] += dv_buffer[:block_seq_len]
            else:
                dk += dk_buffer
                dv += dv_buffer
            if dq.isnan().any() or dk.isnan().any() or dv.isnan().any():
                raise RuntimeError('NaN detected in accumulated ring attention gradients.')
        if step + 1 != kv_comm.world_size:
            kv_comm.wait()
            k, v = next_k, next_v

        next_dk, next_dv = d_kv_comm.send_recv_kv(dk, dv, dk_comm_buffer, dv_comm_buffer)

    d_kv_comm.wait()
    return dq.to(q.dtype).unsqueeze(0), next_dk.to(q.dtype).unsqueeze(0), next_dv.to(q.dtype).unsqueeze(0)


class ZigZagRingFlashAttnVarlenFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens,
        max_seqlen,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        alibi_slopes,
        deterministic,
        return_softmax,
        group,
        backend='flash_attention_2',
    ):
        if softmax_scale is None:
            softmax_scale = q.shape[-1]**(-0.5)

        assert alibi_slopes is None
        k = k.contiguous()
        v = v.contiguous()
        rp_world_size = dist.get_world_size(group)
        local_cu_seqlens = cu_seqlens // rp_world_size
        half_index0 = get_half_index(local_cu_seqlens, front=True)
        half_index1 = get_half_index(local_cu_seqlens, front=False)
        out, softmax_lse = zigzag_ring_flash_attn_varlen_forward(
            group,
            q,
            k,
            v,
            cu_seqlens,
            max_seqlen,
            half_index0,
            half_index1,
            softmax_scale=softmax_scale,
            dropout_p=dropout_p,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=False,
            backend=backend,
        )
        is_half_index_tensor = isinstance(half_index0, torch.Tensor)
        ctx.is_half_index_tensor = is_half_index_tensor
        if is_half_index_tensor:
            ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens, half_index0, half_index1)
        else:
            ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens)
            ctx.half_index0 = half_index0
            ctx.half_index1 = half_index1
        ctx.max_seqlen = max_seqlen
        ctx.dropout_p = dropout_p
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.alibi_slopes = alibi_slopes
        ctx.deterministic = deterministic
        ctx.group = group
        ctx.backend = backend
        return out if not return_softmax else (out, softmax_lse, None)

    @staticmethod
    def backward(ctx, dout, *args):
        if ctx.is_half_index_tensor:
            q, k, v, out, softmax_lse, cu_seqlens, half_index0, half_index1 = ctx.saved_tensors
        else:
            q, k, v, out, softmax_lse, cu_seqlens = ctx.saved_tensors
            half_index0 = ctx.half_index0
            half_index1 = ctx.half_index1
        dq, dk, dv = zigzag_ring_flash_attn_varlen_backward(
            ctx.group,
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens,
            ctx.max_seqlen,
            half_index0,
            half_index1,
            softmax_scale=ctx.softmax_scale,
            dropout_p=ctx.dropout_p,
            causal=ctx.causal,
            window_size=ctx.window_size,
            alibi_slopes=ctx.alibi_slopes,
            deterministic=ctx.deterministic,
            backend=ctx.backend,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None


def zigzag_ring_flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    group=None,
    backend='flash_attention_2',
):
    return ZigZagRingFlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens,
        max_seqlen,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        group,
        backend,
    )
