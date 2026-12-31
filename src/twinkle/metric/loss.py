# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import List, Union

from twinkle.data_format import InputFeature, ModelOutput
from .base import Metric, format_grad_norm


class LossMetric(Metric):
    """The loss metric.

    Args:
        device_mesh: The device mesh
        process_group: The process group to collect data from
    """

    _scalar_gather = True
    _scalar_gather_kinds = {'count': 'int', 'num_tokens': 'int'}
    _scalar_gather_optional_keys = ('channel_loss', )

    def __init__(self, device_mesh, process_group, is_training=True, **kwargs):
        super().__init__(device_mesh, process_group, **kwargs)
        self.is_training = is_training
        self.total_loss = 0
        self.total_count = 0
        # ``None`` (no norm reached the metric) must stay distinguishable from a measured ``0.0``
        # (an update that contributed nothing): the two have opposite remedies.
        self.grad_norm = None
        self.num_tokens = 0
        self.channel_loss = {}
        self.loss_reduction = 'mean'

    @staticmethod
    def _deferred_tensor(value, *, integral=False):
        device = getattr(value, 'device', None)
        if hasattr(value, 'detach') and device is not None and getattr(device, 'type', None) != 'cpu':
            tensor = value.detach()
            if integral:
                if tensor.dtype.is_floating_point:
                    tensor = tensor.round()
                return tensor.long()
            return tensor.float()
        return None

    @classmethod
    def _sum_value(cls, current, value, *, integral=False):
        tensor = cls._deferred_tensor(value, integral=integral)
        if tensor is not None:
            return current + tensor
        number = value.item() if hasattr(value, 'item') else value
        if integral:
            number = int(round(number))
        return current + number

    @staticmethod
    def _number(value, *, integral=False):
        if hasattr(value, 'detach') and hasattr(value, 'item'):
            value = value.detach().item()
        return int(round(value)) if integral else value

    def accumulate(self, inputs: Union[InputFeature, List[InputFeature]], outputs: ModelOutput, **kwargs):
        if 'loss' not in outputs:
            return
        loss = outputs['loss']
        loss_reduction = kwargs.get('loss_reduction', 'mean')
        self.loss_reduction = loss_reduction
        output_num_tokens = outputs.get('num_tokens')
        if output_num_tokens is not None:
            # Sum-reduction losses return float tensors (e.g. CrossEntropyLoss mask.sum().float());
            # token denominators are integral, so keep the metric counter an int.
            self.num_tokens = self._sum_value(self.num_tokens, output_num_tokens, integral=True)
        elif loss_reduction == 'sum':
            if not isinstance(inputs, list):
                inputs = [inputs]
            for input in inputs:
                # Fallback for losses that do not expose an explicit token denominator in outputs.
                labels = input['labels']
                self.num_tokens = self._sum_value(self.num_tokens, (labels >= 0).sum(), integral=True)
        grad_norm = kwargs.get('grad_norm')
        if grad_norm is not None:
            self.grad_norm = grad_norm

        self.total_loss = self._sum_value(self.total_loss, loss)
        self.total_count += 1
        for channel, stats in outputs.get('channel_loss', {}).items():
            current = self.channel_loss.setdefault(channel, [0.0, 0.0])
            current[0] = self._sum_value(current[0], stats[0])
            current[1] = self._sum_value(current[1], stats[1], integral=True)

    def reset(self):
        self.total_loss = 0
        self.total_count = 0
        self.grad_norm = None
        self.num_tokens = 0
        self.channel_loss = {}
        self.loss_reduction = 'mean'

    def calculate(self):
        local_results = [{
            'loss': self._number(self.total_loss),
            'count': self.total_count,
            'grad_norm': self.grad_norm,
            'num_tokens': self._number(self.num_tokens, integral=True),
            'channel_loss': {
                channel: [self._number(stats[0]), self._number(stats[1])]
                for channel, stats in self.channel_loss.items()
            },
        }]
        all_results = self.gather_results(local_results)

        total_loss = sum(r['loss'] for r in all_results)
        total_count = sum(r['count'] for r in all_results)
        # Ranks that never accumulated a norm contribute ``None`` rather than a value, so they are
        # left out of the max instead of dragging it down to a zero that no rank actually measured.
        gathered_norms = [r['grad_norm'] for r in all_results if r['grad_norm'] is not None]
        grad_norm = max(gathered_norms) if gathered_norms else None
        num_tokens = sum(r['num_tokens'] for r in all_results)
        channel_loss = {}
        for row in all_results:
            for channel, stats in row['channel_loss'].items():
                current = channel_loss.setdefault(channel, [0.0, 0.0])
                current[0] += stats[0]
                current[1] += stats[1]
        # A sum-reduced loss reports the token total, so the per-token average divides by it; a
        # pre-normalized loss already is per-token, so its steps average instead.
        if self.loss_reduction == 'sum' and num_tokens > 0:
            avg_loss = total_loss / num_tokens
        elif total_count > 0:
            avg_loss = total_loss / total_count
        else:
            avg_loss = 0.0
        self.reset()
        results = {}
        if avg_loss is not None:
            results['loss'] = f'{avg_loss:.5f}'
        if grad_norm is not None:
            results['grad_norm'] = format_grad_norm(grad_norm)
        if num_tokens > 0 and self.is_training:
            # Same channel name as the GRPO metric's; a later recipe metric overwrites this in the
            # in-order merge. Training-only: eval tokens must not surface under a train/-prefixed key.
            results['train/n_trainable_tokens'] = num_tokens
        for channel in sorted(channel_loss, key=lambda value: '' if value is None else str(value)):
            loss_sum, token_count = channel_loss[channel]
            if token_count > 0:
                results[f'loss_{channel}'] = f'{loss_sum / token_count:.4f}'
        return results
