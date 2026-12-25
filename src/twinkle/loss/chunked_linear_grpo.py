# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import torch
import torch.nn.functional as F
from contextlib import ExitStack
from torch.autograd.function import once_differentiable

from twinkle.data_format import LossOutput
from twinkle.utils.torch_utils import selective_log_softmax
from .grpo import GRPOLoss
from .liger_fused_linear_cross_entropy import _align_hidden_dtype, _readable_weight
from .utils import count_loss_tokens

_SUPPORTED_LOSS_TYPES = frozenset({'grpo', 'gspo', 'bnpo', 'dapo', 'dr_grpo', 'cispo', 'sapo', 'dis', 'fipo'})


def _compute_dtype(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _require_pos_int(value, name: str):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f'{name} must be a positive integer.')


def _require_pos_float(value, name: str):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a positive finite number.')


def _softcap(logits, cap):
    return (logits / cap).tanh() if cap is not None else None


def _project(hidden, weight, bias, temperature, cap):
    logits = F.linear(hidden, weight, bias).to(_compute_dtype(weight))
    tanh = _softcap(logits, cap)
    if tanh is not None:
        logits = cap * tanh
    if temperature != 1.0:
        logits = logits / temperature
    return logits, tanh


def _chunk_logps_and_entropy(hidden, weight, bias, labels, valid, temperature, cap, return_entropy):
    logits, _ = _project(hidden, weight, bias, temperature, cap)
    lse = torch.logsumexp(logits, dim=-1)
    selected = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    logps = (selected - lse).masked_fill(~valid, 0)
    if not return_entropy:
        return logps, None
    probs = (logits - lse.unsqueeze(-1)).exp()
    return logps, (lse - (probs * logits).sum(dim=-1)).masked_fill(~valid, 0)


def _chunk_grad(hidden, weight, bias, labels, valid, temperature, cap, grad_logps, grad_entropies):
    logits, tanh = _project(hidden, weight, bias, temperature, cap)
    probs = logits.softmax(dim=-1)
    if grad_entropies is None:
        del logits
        g_lp = grad_logps.to(probs.dtype).masked_fill(~valid, 0)
        grad = probs
        grad.mul_(-g_lp.unsqueeze(-1))
        grad.scatter_add_(-1, labels.unsqueeze(-1), g_lp.unsqueeze(-1))
    else:
        g_ent = grad_entropies.to(probs.dtype).masked_fill(~valid, 0)
        expected = (probs * logits).sum(dim=-1, keepdim=True)
        grad = probs * (g_ent.unsqueeze(-1) * (expected - logits))
        del logits
        if grad_logps is not None:
            g_lp = grad_logps.to(probs.dtype).masked_fill(~valid, 0)
            grad.sub_(probs * g_lp.unsqueeze(-1))
            grad.scatter_add_(-1, labels.unsqueeze(-1), g_lp.unsqueeze(-1))
        del probs
    if temperature != 1.0:
        grad.div_(temperature)
    if tanh is not None:
        grad.mul_(1 - tanh.square())
        del tanh
    # The gradient crosses the same cast as in linear(...).float().
    return grad.to(weight.dtype)


class _ChunkedLinearLogProbs(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, bias, labels, valid, chunk_size, temperature, cap, return_entropy):
        ctx.save_for_backward(hidden, weight, bias, labels, valid)
        ctx.options = chunk_size, temperature, cap, return_entropy
        n_tokens = labels.numel()
        dtype = _compute_dtype(weight)
        logps = hidden.new_empty(n_tokens, dtype=dtype)
        entropies = hidden.new_empty(n_tokens, dtype=dtype) if return_entropy else None
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, n_tokens, chunk_size):
                chunk = slice(start, start + chunk_size)
                chunk_logps, chunk_ent = _chunk_logps_and_entropy(hidden[chunk], weight, bias, labels[chunk],
                                                                  valid[chunk], temperature, cap, return_entropy)
                logps[chunk] = chunk_logps
                if entropies is not None:
                    entropies[chunk] = chunk_ent
        return (logps, entropies) if return_entropy else logps

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        hidden, weight, bias, labels, valid = ctx.saved_tensors
        chunk_size, temperature, cap, return_entropy = ctx.options
        grad_logps = grad_outputs[0]
        grad_entropies = grad_outputs[1] if return_entropy else None
        if grad_logps is None and grad_entropies is None:
            return (None, ) * 9
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        dtype = _compute_dtype(weight)
        dh = torch.zeros_like(hidden) if need_hidden else None
        dw = torch.zeros_like(weight, dtype=dtype) if need_weight else None
        db = torch.zeros_like(bias, dtype=dtype) if need_bias else None
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, labels.numel(), chunk_size):
                chunk = slice(start, start + chunk_size)
                h = hidden[chunk]
                grad = _chunk_grad(
                    h,
                    weight,
                    bias,
                    labels[chunk],
                    valid[chunk],
                    temperature,
                    cap,
                    None if grad_logps is None else grad_logps[chunk],
                    None if grad_entropies is None else grad_entropies[chunk],
                )
                if dh is not None:
                    dh[chunk] = grad @ weight
                if dw is not None:
                    dw.addmm_(grad.T.to(dtype), h.to(dtype))
                if db is not None:
                    db.add_(grad.sum(dim=0, dtype=dtype))
                del grad
        return dh, None if dw is None else dw.to(weight.dtype), None if db is None else db.to(bias.dtype), *([None] * 6)


def _recomputable_param(stack, param):
    if param is None:
        return None
    if hasattr(param, 'ds_id'):
        if param.requires_grad:
            raise ValueError('Chunked linear GRPO does not support a trainable ZeRO-3 output projection.')
        # The gather restores the empty ZeRO shard on exit. Keep an independent view of the
        # gathered storage (detach has a separate TensorImpl) for backward recomputation.
        with _readable_weight(param) as full:
            return full.detach()
    return stack.enter_context(_readable_weight(param))


def _unscatter(values, indices, total, shape):
    if values is None:
        return None
    if indices is None:
        return values.view(shape)
    return values.new_zeros(total).index_copy(0, indices, values).view(shape)


class ChunkedLinearGRPOLoss(GRPOLoss):
    """Plain PyTorch GRPO-family policy-gradient loss with token-chunked output projection.

    The Transformers backend supplies hidden states and an internal linear head when no other
    consumer needs materialized logits. Per-token log probabilities (and optional entropies) are
    computed in ``chunk_size`` token chunks and recomputed during backward, avoiding a full
    ``(B, T, V)`` logits tensor while matching Twinkle's standard ``GRPOLoss`` family across
    ``grpo``, ``gspo``, ``bnpo``, ``dapo``, ``dr_grpo``, ``cispo``, ``sapo``, ``dis``, and ``fipo``.
    """

    require_logits = True
    require_logps = False
    fused_lm_head = True

    def __init__(
        self,
        chunk_size: int = 1024,
        epsilon: float = 0.2,
        epsilon_high: float | None = None,
        beta: float = 0.0,
        temperature: float = 1.0,
        loss_type: str = 'grpo',
        max_completion_length: int | None = None,
        importance_sampling_level: str | None = None,
        token_mean_scope: str = 'micro',
        sapo_temperature_pos: float = 1.0,
        sapo_temperature_neg: float = 1.05,
        detach_importance_weight: bool = True,
        entropy_coef: float = 0.0,
        softcap: float | None = None,
        skip_ignored_tokens: bool = True,
        ignore_index: int = -100,
        **kwargs,
    ):
        _require_pos_int(chunk_size, 'chunk_size')
        _require_pos_float(temperature, 'temperature')
        if softcap is not None:
            _require_pos_float(softcap, 'softcap')
        if loss_type not in _SUPPORTED_LOSS_TYPES:
            raise ValueError(f'Unknown loss_type={loss_type!r}. Expected one of {sorted(_SUPPORTED_LOSS_TYPES)}.')
        if token_mean_scope not in ('micro', 'global'):
            raise ValueError(f"token_mean_scope must be 'micro' or 'global', got {token_mean_scope!r}.")
        if importance_sampling_level is None:
            importance_sampling_level = 'sequence' if loss_type == 'gspo' else 'token'
        if importance_sampling_level not in ('token', 'sequence', 'sequence_token'):
            raise ValueError(f'Unknown importance_sampling_level={importance_sampling_level!r}.')
        if loss_type == 'gspo' and importance_sampling_level == 'token':
            raise ValueError("loss_type='gspo' requires sequence-level importance sampling.")
        if loss_type == 'dis':
            eff_high = epsilon if epsilon_high is None else epsilon_high
            if not 0.0 <= epsilon < 1.0 or eff_high < 0.0:
                raise ValueError(f'DIS requires 0 <= epsilon < 1 and epsilon_high >= 0, got {epsilon}, {eff_high}.')
            if importance_sampling_level != 'token':
                raise ValueError("DIS requires importance_sampling_level='token'.")
        if loss_type == 'dr_grpo' or max_completion_length is not None:
            _require_pos_int(max_completion_length, 'max_completion_length')
        if loss_type == 'sapo':
            _require_pos_float(sapo_temperature_pos, 'sapo_temperature_pos')
            _require_pos_float(sapo_temperature_neg, 'sapo_temperature_neg')
        if (kwargs.get('enable_sampling_replay') or kwargs.get('score_centering')
                or kwargs.get('sdar_loss_coef', 0.0) > 0):
            raise ValueError('ChunkedLinearGRPOLoss does not support sampling replay, score centering, or SDAR.')

        super().__init__(
            epsilon=epsilon,
            epsilon_high=epsilon_high,
            beta=beta,
            entropy_coef=entropy_coef,
            ignore_index=ignore_index,
            importance_sampling_level=importance_sampling_level,
            loss_type=loss_type,
            **kwargs,
        )
        if self._advanced and loss_type in ('bnpo', 'dapo') and token_mean_scope == 'global':
            raise ValueError("token_mean_scope='global' cannot be combined with advanced GRPO controls.")

        # GRPOLoss.__init__ resets require_logits on the instance; restore the fused-head contract.
        self.require_logits = True
        self.require_logps = False
        self.fused_lm_head = True
        self.chunk_size = chunk_size
        self.temperature = float(temperature)
        self.max_completion_length = max_completion_length
        self.token_mean_scope = token_mean_scope
        self.sapo_temperature_pos = float(sapo_temperature_pos)
        self.sapo_temperature_neg = float(sapo_temperature_neg)
        self.detach_importance_weight = detach_importance_weight
        self.softcap = softcap
        self.skip_ignored_tokens = skip_ignored_tokens
        self.reduction = 'sum' if (loss_type in ('bnpo', 'dapo') and token_mean_scope == 'global') else 'mean'

    def batch_normalizer(self, inputs):
        if not (self.loss_type in ('bnpo', 'dapo') and self.token_mean_scope == 'global'):
            return None
        return sum(
            int(self._resolve_loss_mask(row,
                                        torch.as_tensor(row['labels']).reshape(1, -1)).sum().item()) for row in inputs)

    def micro_batch_scale(self, inputs, indices):
        if self.loss_type in ('bnpo', 'dapo') and self.token_mean_scope == 'global':
            return 1.0
        if self.loss_type in ('cispo', 'dis'):
            mask_fn = None if self._advanced else self._resolve_loss_mask
            counts = [count_loss_tokens(row, self.ignore_index, loss_mask_fn=mask_fn) for row in inputs]
            total = sum(counts)
            return sum(counts[i] for i in indices) / total if total else 0.0
        return super().micro_batch_scale(inputs, indices)

    def _compute_log_importance_weights(self, per_token_logps, per_token_old_logps, loss_mask):
        if self.loss_type == 'dis':
            return (per_token_logps - per_token_old_logps).clamp(min=-80.0, max=80.0)
        return super()._compute_log_importance_weights(per_token_logps, per_token_old_logps, loss_mask)

    def _compute_per_token_loss(self, ratio, advantages, per_token_logps):
        if self.loss_type == 'cispo':
            return -torch.clamp(ratio, max=1 + self.epsilon_high).detach() * advantages * per_token_logps
        if self.loss_type == 'dis':
            trusted = (ratio > 1 - self.epsilon) & (ratio < 1 + self.epsilon_high)
            weight = torch.where(trusted, ratio, torch.zeros_like(ratio))
            return -(weight.detach() if self.detach_importance_weight else weight) * advantages * per_token_logps
        if self.loss_type == 'sapo':
            gate_pos = torch.sigmoid(self.sapo_temperature_pos * (ratio - 1)) * (4.0 / self.sapo_temperature_pos)
            gate_neg = torch.sigmoid(self.sapo_temperature_neg * (ratio - 1)) * (4.0 / self.sapo_temperature_neg)
            return -torch.where(advantages > 0, gate_pos, gate_neg) * advantages
        return super()._compute_per_token_loss(ratio, advantages, per_token_logps)

    def _aggregate_loss(self, per_token_loss, loss_mask, **kwargs):
        if self.loss_type in ('bnpo', 'dapo'):
            summed = (per_token_loss * loss_mask).sum()
            return summed if self.token_mean_scope == 'global' else summed / loss_mask.sum().clamp(min=1.0)
        if self.loss_type == 'dr_grpo':
            return (per_token_loss * loss_mask).sum() / (loss_mask.shape[0] * self.max_completion_length)
        if self.loss_type in ('cispo', 'dis'):
            num_items = kwargs.get('num_items_in_batch', loss_mask.sum().clamp(min=1.0))
            return (per_token_loss * loss_mask).sum() / num_items
        return super()._aggregate_loss(per_token_loss, loss_mask, **kwargs)

    def _loss_num_tokens(self, loss_mask):
        if self.loss_type in ('bnpo', 'dapo') and self.token_mean_scope == 'global':
            return loss_mask.sum().clamp(min=1.0)
        return 0

    def _prepare_labels_and_source(self, inputs, outputs):
        labels = inputs.get('labels')
        if labels is None:
            raise AssertionError("inputs must contain 'labels'")
        source = outputs['logits']
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        labels = labels.to(device=source.device, dtype=torch.long)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if source.dim() == 2:
            source = source.unsqueeze(0)
        if source.shape[0] != labels.shape[0] or source.shape[1] < labels.shape[1]:
            raise ValueError('Labels must match the batch and sequence dimensions of the model output.')
        if source.shape[1] != labels.shape[1]:
            # Some MLLMs prepend visual tokens to the sequence; align on the label tail.
            source = source[:, -labels.shape[1]:]
        return labels, source

    def _valid_mask(self, inputs, labels):
        return labels.ne(self.ignore_index) if self._advanced else self._resolve_loss_mask(inputs, labels)

    def _chunked_logps(self, inputs, outputs, head, *, temperature, advantages):
        labels, hidden = self._prepare_labels_and_source(inputs, outputs)
        valid = self._valid_mask(inputs, labels)
        hidden_flat = hidden.reshape(-1, hidden.shape[-1])
        valid_flat = valid.reshape(-1)
        safe_labels = labels.reshape(-1).masked_fill(~valid_flat, 0)

        with ExitStack() as stack:
            weight = _recomputable_param(stack, head.weight)
            bias = _recomputable_param(stack, getattr(head, 'bias', None))
            if advantages is None:
                empty = _align_hidden_dtype(hidden_flat[:0], weight)
                zero_logps = _ChunkedLinearLogProbs.apply(
                    empty,
                    weight,
                    bias,
                    safe_labels[:0],
                    valid_flat[:0],
                    self.chunk_size,
                    temperature,
                    self.softcap,
                    False,
                )
                return labels, None, None, LossOutput(loss=zero_logps.sum() * 0.0, num_tokens=0)

            indices = None
            hidden_in, labels_in, valid_in = hidden_flat, safe_labels, valid_flat
            if self.skip_ignored_tokens:
                idx = valid_flat.nonzero(as_tuple=True)[0]
                if idx.numel() != valid_flat.numel():
                    indices = idx
                    hidden_in = hidden_flat.index_select(0, idx)
                    labels_in, valid_in = safe_labels[idx], valid_flat[idx]

            result = _ChunkedLinearLogProbs.apply(
                _align_hidden_dtype(hidden_in, weight),
                weight,
                bias,
                labels_in,
                valid_in,
                self.chunk_size,
                temperature,
                self.softcap,
                self.require_entropy,
            )

        selected_logps, selected_entropies = result if self.require_entropy else (result, None)
        n_total = valid_flat.numel()
        return (
            labels,
            _unscatter(selected_logps, indices, n_total, labels.shape),
            _unscatter(selected_entropies, indices, n_total, labels.shape),
            None,
        )

    def __call__(
        self,
        inputs,
        outputs,
        *,
        old_logps=None,
        ref_logps=None,
        advantages=None,
        truncated=None,
        temperature: float | None = None,
        **kwargs,
    ):
        temp = self.temperature if temperature is None else float(temperature)
        _require_pos_float(temp, 'temperature')

        labels = logps = entropies = None
        head = outputs.get('lm_head')
        if head is not None and getattr(head, 'weight', None) is not None:
            labels, logps, entropies, early = self._chunked_logps(
                inputs, outputs, head, temperature=temp, advantages=advantages)
            if early is not None:
                return early
        elif outputs.get('logps') is None and outputs.get('logits') is not None:
            # Unpatched forward without pre-computed logps: derive from materialized logits.
            labels, logits = self._prepare_labels_and_source(inputs, outputs)
            safe_labels = labels.masked_fill(~self._valid_mask(inputs, labels), 0)
            if self.softcap is not None or temp != 1.0:
                logits = logits.to(_compute_dtype(logits))
                if self.softcap is not None:
                    logits = self.softcap * _softcap(logits, self.softcap)
                if temp != 1.0:
                    logits = logits / temp
            derived = selective_log_softmax(
                logits, safe_labels, return_entropy=self.require_entropy, vocab_parallel=False)
            logps, entropies = derived if self.require_entropy else (derived, None)

        resolved_inputs, resolved_outputs = inputs, outputs
        if logps is not None:
            if not (torch.is_tensor(inputs['labels']) and inputs['labels'].device == labels.device):
                resolved_inputs = {**inputs, 'labels': labels}
            resolved_outputs = {**outputs, 'logps': logps}
            if entropies is not None:
                resolved_outputs['entropies'] = entropies

        return super().__call__(
            resolved_inputs,
            resolved_outputs,
            old_logps=old_logps,
            ref_logps=ref_logps,
            advantages=advantages,
            truncated=truncated,
            **kwargs,
        )
