# Copyright (c) ModelScope Contributors. All rights reserved.
import math
from dataclasses import dataclass, field
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from typing import Any, Dict, List, Optional

from twinkle import DeviceMesh
from twinkle.data_format import InputFeature, ModelOutput
from twinkle.loss import Loss
from twinkle.metric import Metric
from twinkle.processor import InputProcessor
from twinkle.template import Template
from twinkle.utils.framework import Torch


@dataclass
class TrainStatus:
    """Status for training or evaluation.

    Encapsulates inputs, outputs, loss, tokens count and metrics for a training/eval step.
    """
    inputs: List[InputFeature] = None
    outputs: ModelOutput = None
    loss_value: Any = None
    num_tokens: int = 0
    metrics: List[Metric] = field(default_factory=list)
    forward_kwargs: Dict[str, Any] = field(default_factory=dict)
    loss_reduction: Optional[str] = None


@dataclass
class BaseOptimizerGroup:
    """Base optimizer group with common fields for training.

    Subclasses: OptimizerGroup (Transformers), MegatronOptimizerGroup (Megatron)
    """
    adapter_name: str = None
    adapter_config: Any = None
    optimizer: Optimizer = None
    lr_scheduler: LRScheduler = None
    loss_instance: Loss = None
    loss_registry: Dict[str, Loss] = field(default_factory=dict)
    train_status: TrainStatus = None
    eval_status: TrainStatus = None
    # Which status this group's latest forward recorded into. The module's train/eval flag is shared by
    # every tenant of a multi-LoRA model, so another tenant's call in between would flip it.
    last_forward_training: Optional[bool] = None
    template: Template = None
    processor: InputProcessor = None
    gradient_accumulation_steps: int = 1
    cur_step: int = 0
    _dp_group: Any = None
    _device_mesh: DeviceMesh = None
    _last_grad_norm: Optional[float] = None
    _last_lrs: Any = None
    pending_backward: bool = False
    pending_failed: bool = False
    pending_loss: float = 0.0
    _metric_cache_released: bool = False
    #: Additive units and raw objective accumulated across a streaming optimizer update.
    pending_units: float = 0.0
    pending_raw_loss: float = 0.0
    #: Identity and scale guard for one streaming transaction.
    pending_streaming: bool = False
    pending_loss_key: Optional[str] = None
    pending_loss_weight: Optional[float] = None
    pending_grad_scale: Optional[float] = None

    def set_loss(self, loss: Loss, loss_key: Optional[str] = None) -> None:
        if loss_key is None:
            self.loss_registry.clear()
            self.loss_instance = loss
            return
        if not isinstance(loss_key, str) or not loss_key:
            raise ValueError('loss_key must be a non-empty string')
        self.loss_registry[loss_key] = loss

    def get_loss(self, loss_key: Optional[str] = None) -> Loss:
        if loss_key is not None:
            try:
                return self.loss_registry[loss_key]
            except KeyError as exc:
                raise ValueError(
                    f'Unknown loss_key={loss_key!r}; registered keys are {list(self.loss_registry)}') from exc
        if len(self.loss_registry) == 1:
            return next(iter(self.loss_registry.values()))
        if len(self.loss_registry) > 1:
            # With keyed losses AND a keyless primary, the keyless getter means the primary training
            # loss: probe/eval callers never carry a key and must keep working (e.g. CHORD's keyed loss).
            if self.loss_instance is not None:
                return self.loss_instance
            raise ValueError(f'loss_key is required when multiple losses are registered: {list(self.loss_registry)}')
        return self.loss_instance

    def prepare_backward_transaction(self,
                                     finalize_gradients: bool,
                                     loss_weight: float,
                                     *,
                                     streaming: bool = False,
                                     loss_key: Optional[str] = None) -> bool:
        """Validate and open/complete a backward transaction.

        The legacy CHORD path permits one deferred and one final RPC. Streaming mode
        permits any number of deferred RPCs before the final RPC while preserving the
        same interruption fencing. A streaming transaction is bound to one loss key and
        cannot be mixed with a legacy deferred transaction.
        """
        if not math.isfinite(loss_weight) or loss_weight < 0:
            raise ValueError(f'loss_weight must be finite and non-negative, got {loss_weight}')
        if self.pending_failed:
            raise RuntimeError('The backward transaction was interrupted; its gradients cannot be reused safely. '
                               'Reinitialize the model/optimizer state before continuing.')
        completing_pending = self.pending_backward
        if completing_pending:
            if streaming and not self.pending_streaming:
                raise RuntimeError('Cannot start a streaming update while a legacy deferred backward is pending.')
            if not streaming and self.pending_streaming:
                raise ValueError('A streaming transaction must be finalized with streaming=True.')
            if streaming and loss_key != self.pending_loss_key:
                raise ValueError(
                    f'Streaming transaction is bound to loss_key={self.pending_loss_key!r}, got {loss_key!r}.')
            if streaming and not math.isclose(loss_weight, self.pending_loss_weight, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError('Streaming transaction is bound to '
                                 f'loss_weight={self.pending_loss_weight!r}, got {loss_weight!r}.')
        if not finalize_gradients:
            if completing_pending and not streaming:
                raise RuntimeError('A deferred backward is already pending; finalize it before starting another one.')
            if streaming:
                if not completing_pending:
                    self.pending_loss_key = loss_key
                    self.pending_loss_weight = float(loss_weight)
                self.pending_streaming = True
            self.pending_backward = True
            self.pending_failed = True
        elif completing_pending:
            self.pending_failed = True
        return completing_pending

    def record_transaction_loss(self, local_loss: float, finalize_gradients: bool) -> float:
        if not finalize_gradients:
            self.pending_loss = float(local_loss)
            self.pending_failed = False
            return float(local_loss)
        total_loss = self.pending_loss + float(local_loss) if self.pending_backward else float(local_loss)
        self.reset_backward_transaction()
        return total_loss

    def streaming_total_units(self, local_units: float) -> float:
        if not math.isfinite(local_units) or local_units < 0:
            raise ValueError(f'streaming units must be finite and non-negative, got {local_units}')
        return self.pending_units + float(local_units)

    def record_streaming_transaction(self, raw_loss: float, units: float, finalize_gradients: bool) -> float:
        """Accumulate one chunk's additive objective and optionally close the update."""
        if not math.isfinite(raw_loss):
            raise ValueError(f'streaming loss must be finite, got {raw_loss}')
        if not math.isfinite(units) or units < 0:
            raise ValueError(f'streaming units must be finite and non-negative, got {units}')
        self.pending_units += float(units)
        self.pending_raw_loss += float(raw_loss)
        self.pending_failed = False
        total = self.pending_raw_loss / self.pending_units if self.pending_units > 0 else 0.0
        if not finalize_gradients:
            return total
        self.reset_backward_transaction()
        return total

    def reset_backward_transaction(self) -> None:
        self.pending_backward = False
        self.pending_failed = False
        self.pending_loss = 0.0
        self.pending_units = 0.0
        self.pending_raw_loss = 0.0
        self.pending_streaming = False
        self.pending_loss_key = None
        self.pending_loss_weight = None
        self.pending_grad_scale = None

    def require_finalized(self, operation: str) -> None:
        if self.pending_failed:
            raise RuntimeError(f'Cannot {operation}: the backward transaction was interrupted and its gradients '
                               'cannot be reused safely. Reinitialize the model/optimizer state before continuing.')
        if self.pending_backward:
            raise RuntimeError(f'Cannot {operation} while a deferred backward is pending; call forward_backward with '
                               'finalize_gradients=True first.')

    def do_grad_sync(self, gradient_accumulation_steps: Optional[int] = None) -> bool:
        if gradient_accumulation_steps is None:
            gradient_accumulation_steps = self.gradient_accumulation_steps
        else:
            self.gradient_accumulation_steps = gradient_accumulation_steps
        return gradient_accumulation_steps == 1 or (self.cur_step > 0
                                                    and self.cur_step % gradient_accumulation_steps == 0)

    def _get_lr(self):
        """Get learning rates from optimizer. Override in subclass."""
        return []

    def _metric_kwargs(self, status: TrainStatus, metric_step: Optional[int] = None) -> Dict[str, Any]:
        """Use actual optimizer state while retaining the selected loss's reduction."""
        forward_kwargs = dict(status.forward_kwargs)
        loss_key = forward_kwargs.pop('_metric_loss_key', None)
        return {
            **forward_kwargs,
            'lr': self._last_lrs if self._last_lrs is not None else self._get_lr(),
            'step': self.cur_step - 1 if metric_step is None else metric_step,
            'gradient_accumulation_steps': self.gradient_accumulation_steps,
            'grad_norm': self._last_grad_norm,
            'loss_reduction': status.loss_reduction or getattr(self.get_loss(loss_key), 'reduction', 'mean'),
        }

    def accumulate_metrics(self, is_training, include_default: bool = True, metric_step: Optional[int] = None):
        """Accumulate metrics through one argument merge and keyed-loss dispatch."""
        status = self.train_status if is_training else self.eval_status
        if not status.metrics or status.inputs is None or status.outputs is None:
            return
        loss_key = status.forward_kwargs.get('_metric_loss_key')
        metric_kwargs = self._metric_kwargs(status, metric_step)
        for metric in status.metrics:
            metric_loss_key = getattr(metric, '_twinkle_loss_key', None)
            if metric_loss_key != loss_key or (metric_loss_key is None and not include_default):
                continue
            metric.accumulate(status.inputs, status.outputs, **metric_kwargs)

    def calculate_metrics(self, is_training):
        """Calculate and return metrics."""
        self.accumulate_metrics(is_training)
        status = self.train_status if is_training else self.eval_status
        # The DP gather is the first use of its NCCL communicator, whose own cudaMalloc draws on
        # memory outside torch's allocator; release the cache first or the tightest rank fails inside.
        if status.metrics and not self._metric_cache_released:
            self._metric_cache_released = True
            # Torch.empty_cache() releases the cache of the accelerator in use
            # (CUDA, Ascend NPU, ...) and does nothing when there is none.
            Torch.empty_cache()
        results = {}
        for metric in status.metrics:
            results.update(metric.calculate())
        status.inputs = None
        status.outputs = None
        return results
