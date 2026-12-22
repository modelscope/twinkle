# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import itertools
import json
import threading
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from peft import LoraConfig

from twinkle.protocol.types import model as model_types
from twinkle.protocol.types.component import DataRef
from twinkle.protocol.types.lifecycle import UploadProgress
from twinkle.utils.logger import get_logger
from twinkle_client._request_builder import build_request, to_wire_value
from twinkle_client._training_releases import RELEASE_TIMEOUT_SECONDS, _TrainingRelease
from twinkle_client.exceptions import TaskWaitTimeoutError
from twinkle_client.http import ClientTransport
from twinkle_client.http.context import capture_transport
from twinkle_client.operations import _guarded_operation

logger = get_logger()


def _data_refs(inputs: DataRef | list[DataRef]) -> list[dict[str, Any]]:
    """Encode one or more opaque references for a DataPlane model endpoint."""
    refs = [inputs] if isinstance(inputs, DataRef) else list(inputs)
    if not refs:
        raise ValueError('at least one DataRef is required')
    if not all(isinstance(item, DataRef) for item in refs):
        raise TypeError('data-plane model inputs must contain only DataRef values')
    return [item.model_dump() for item in refs]


class MultiLoraTransformersModel:
    """Client wrapper for TrainableModel over server HTTP endpoints.

    Each method builds its endpoint's request model, so misspelled or wrongly-typed
    arguments fail in-process with no request sent; undeclared arguments (loss inputs,
    plugin constructor arguments) route into the model's passthrough region.
    """

    def __init__(
        self,
        model_id: str,
        *,
        transport: ClientTransport | None = None,
    ):
        """Initialize a model wrapper bound to one immutable request identity."""
        self._transport = capture_transport(transport)

        if '://' in model_id:
            model_id = model_id.split('://')[1]
        self.model_id = model_id
        self.server_url = f'{self._transport.context.base_url}/model/{model_id}/twinkle'
        self.adapter_name = None
        self._training_ids: dict[str, str] = {}
        self._creating: set[str] = set()
        self._training_lock = threading.Lock()
        self._training_changed = threading.Condition(self._training_lock)
        self._close_lock = threading.Lock()
        self._closing = False
        # Monotonic per-client seq for idempotent dedup: the server dedups on
        # (training_id, session, operation, seq_id); reserved once per call, reused on retry.
        self._seq_counter = itertools.count(1)
        self._seq_lock = threading.Lock()
        # The server-side component is created lazily on first use rather than in
        # __init__, so constructing the wrapper performs no network I/O.
        self._created = False
        self._create_lock = threading.Lock()
        self._completed_step_calls = 0
        self._last_checkpoint = None

    @property
    def completed_step_calls(self) -> int:
        """Successful step/clip_grad_and_step replies on this object, not device-update proof."""
        with self._training_lock:
            return self._completed_step_calls

    @property
    def last_checkpoint(self):
        """Last successful save response, retained even when the caller's wait is interrupted."""
        with self._training_lock:
            return self._last_checkpoint

    # ── Request plumbing ──

    def _ensure_created(self) -> None:
        """Create the server-side model component once, on first use; idempotent and thread-safe.

        Deferred out of ``__init__`` so construction performs no network I/O.
        """
        if self._created:
            return
        with self._create_lock:
            if self._created:
                return
            response = self._transport.post(f'{self.server_url}/create', json_data={'training_handles': True})
            if response.json().get('training_handles') is not True:
                raise RuntimeError('Server does not support training handles; upgrade Twinkle server and SDK together.')
            self._created = True

    _SEQUENCED_ENDPOINTS = frozenset({
        'forward_backward',
        'forward_backward_from_data_plane',
        'backward',
        'step',
        'lr_step',
        'clip_grad_and_step',
        'cancel_streaming_update',
    })

    def _training_values(self, values: dict[str, Any]) -> dict[str, Any]:
        """Choose the label and its handle together, under one lock."""
        with self._training_lock:
            name = values.get('adapter_name', self.adapter_name)
            training_id = values.get('training_id') or self._training_ids.get(name)
        if training_id is None:
            raise RuntimeError('Create this training with add_adapter_to_model on this object before using it.')
        return {**values, 'adapter_name': name, 'training_id': training_id}

    @_guarded_operation
    def _submit(self, endpoint: str, model_cls, response_cls, *, on_progress=None, on_outcome_unknown=None, **values):
        """Validate once, then send with a stable handle and retry identity."""
        if issubclass(model_cls, model_types.TrainingRequest):
            values = self._training_values(values)
        if endpoint in self._SEQUENCED_ENDPOINTS:
            if 'seq_id' in values:
                raise TypeError('seq_id is managed by the client')
            values['seq_id'] = self._next_seq_id()
        body = build_request(model_cls, **values)
        self._ensure_created()
        url = f'{self.server_url}/{endpoint}'
        if on_outcome_unknown is None:
            response = self._transport.post_model(url, body)
            progress_args = {} if on_progress is None else {'on_progress': on_progress}
            result = self._await_task(response, response_cls, **progress_args)
        else:
            from twinkle_client._future import submit_tracked_task

            result = submit_tracked_task(
                self._transport, url, body, response_cls, on_outcome_unknown,
                request_id=body.tracked_request_id(), retry_submit=True)
        with self._training_lock:
            if endpoint in {'step', 'clip_grad_and_step'}:
                self._completed_step_calls += 1
            if endpoint == 'save':
                self._last_checkpoint = result
        return result

    def _await_task(self, response, model_cls, *, on_progress=None):
        """Resolve a submit response: blocks until terminal, returns the deserialized
        ``model_cls`` result (or ``None``), raises ``TaskFailedError`` on failure."""
        from twinkle_client._future import resolve_response
        return resolve_response(response, model_cls, transport=self._transport, on_progress=on_progress)

    def _next_seq_id(self) -> int:
        """Reserve the next monotonic seq_id for a stateful op (dedup key with session)."""
        with self._seq_lock:
            return next(self._seq_counter)

    # ── Adapter lifecycle ──

    @_guarded_operation
    def add_adapter_to_model(
        self,
        adapter_name: str,
        config: LoraConfig | Mapping[str, Any] | None = None,
        **kwargs,
    ) -> str | None:
        """Add a new adapter to the model and return the server-side training id.

        Pass a peft ``LoraConfig`` (or its dict form) for LoRA training against a
        LoRA-mode deployment; ``config=None`` for full-parameter training against a
        ``train_mode: full`` deployment. The id names the server-side run (checkpoint
        store, training-run API, explicit stop).
        """
        if isinstance(config, Mapping):
            from peft import LoraConfig

            validated = LoraConfig(**config)
            # Only send the requested options. Client PEFT defaults can include fields
            # that the server's PEFT version does not know. Admission also needs the rank.
            config = json.dumps({**to_wire_value(config), 'r': validated.r, '_TWINKLE_TYPE_': 'LoraConfig'})
        save_dir = kwargs.pop('save_dir', None)
        if save_dir:
            save_dir = Path(save_dir).expanduser().resolve().as_posix()
        with self._training_lock:
            if self._closing:
                raise RuntimeError('This model handle is closing and cannot create new trainings.')
            if adapter_name in self._creating:
                raise RuntimeError('A training with this adapter_name is already being created on this object.')
            if adapter_name in self._training_ids:
                raise RuntimeError('A training with this adapter_name already exists on this object; release it first.')
            self._creating.add(adapter_name)
        try:
            result = self._submit(
                'add_adapter_to_model',
                model_types.AddAdapterRequest,
                model_types.TrainingHandleResponse,
                client_create_id=uuid.uuid4().hex,
                adapter_name=adapter_name,
                config=config,
                save_dir=save_dir,
                **kwargs)
            with self._training_lock:
                releases = self._transport._training_releases
                if releases is not None:
                    releases.add(self._adapter_release(adapter_name, result.training_id))
                self._training_ids[adapter_name] = result.training_id
                self.adapter_name = adapter_name
            return result.training_id
        finally:
            with self._training_changed:
                self._creating.discard(adapter_name)
                self._training_changed.notify_all()

    def close(self) -> None:
        """Release only bindings created by this handle, keeping failed bindings available for retry.

        Teardown waits on a time budget: a release whose backend already died never settles, and
        an unbounded retrieve here would hang the process after the original training error. A
        release that ran out of it stays bound for a retry (the server's lease expires it).
        """
        with self._close_lock:
            with self._training_changed:
                self._closing = True
                self._training_changed.wait_for(lambda: not self._creating)
                names = list(self._training_ids)
            failures = []
            deadline = monotonic() + RELEASE_TIMEOUT_SECONDS
            for name in names:
                try:
                    self.remove_adapter(name, deadline=deadline)
                except (TimeoutError, TaskWaitTimeoutError) as error:
                    logger.warning('Did not confirm the release of client-owned training %s: %s', name, error)
                except BaseException as error:
                    failures.append(error)
                    logger.exception('Failed to release client-owned training %s.', name)
            if failures:
                raise BaseExceptionGroup('Model binding cleanup is incomplete', failures)

    @_guarded_operation
    def remove_adapter(self, adapter_name: str | None = None, *, deadline: float | None = None) -> None:
        """Release one client-owned adapter from the training component.

        ``deadline`` (monotonic seconds) bounds both the submit and the retrieve long-poll; the
        interactive call leaves it unset and keeps waiting for the server as before.
        """
        name = adapter_name or self.adapter_name
        with self._training_lock:
            training_id = self._training_ids.get(name)
        if training_id is None:
            raise RuntimeError('Create this training with add_adapter_to_model on this object before using it.')
        release = self._adapter_release(name, training_id)
        if deadline is None:
            release.confirm(release.submit(self._transport), self._transport)
        else:
            release.release_within(self._transport, deadline)

    def _adapter_release(self, name, training_id):
        return _TrainingRelease(
            f'{self.server_url}/remove_adapter',
            model_types.AdapterRequest(adapter_name=name, training_id=training_id),
            lambda: self._forget_training(name, training_id),
        )

    def _forget_training(self, name: str, training_id: str) -> None:
        """A late response must never erase a newer same-name binding."""
        with self._training_lock:
            if self._training_ids.get(name) == training_id:
                self._training_ids.pop(name, None)
                if name == self.adapter_name:
                    self.adapter_name = None
            releases = self._transport._training_releases
            if releases is not None:
                releases.discard(training_id)

    # ── Inline forward family ──

    def forward(self, inputs: Any, **kwargs) -> model_types.ForwardResponse:
        """Execute forward pass on inline model inputs."""
        return self._submit('forward', model_types.ForwardRequest, model_types.ForwardResponse, inputs=inputs, **kwargs)

    def forward_only(self, inputs: Any, **kwargs) -> model_types.ForwardResponse:
        """Execute forward pass without gradient computation on inline inputs."""
        return self._submit(
            'forward_only', model_types.ForwardOnlyRequest, model_types.ForwardResponse, inputs=inputs, **kwargs)

    def forward_backward(self, inputs: Any, **kwargs) -> model_types.ForwardBackwardResponse:
        """Execute combined forward and backward pass on inline inputs."""
        return self._submit(
            'forward_backward',
            model_types.ForwardBackwardTaskRequest,
            model_types.ForwardBackwardResponse,
            inputs=inputs,
            **kwargs)

    def calculate_loss(self, **kwargs) -> model_types.CalculateLossResponse:
        """Calculate loss from model outputs."""
        return self._submit('calculate_loss', model_types.AdapterRequest, model_types.CalculateLossResponse, **kwargs)

    def get_train_configs(self, **kwargs) -> model_types.GetTrainConfigsResponse:
        """Get training configs."""
        return self._submit('get_train_configs', model_types.AdapterRequest, model_types.GetTrainConfigsResponse,
                            **kwargs)

    def backward(self, **kwargs) -> None:
        """Execute backward pass."""
        self._submit('backward', model_types.AdapterRequest, None, **kwargs)

    def streaming_unsupported_reason(self, **kwargs) -> str | None:
        """Return why chunked streaming updates are unavailable, or ``None`` when supported."""
        result = self._submit(
            'streaming_unsupported_reason',
            model_types.AdapterRequest,
            model_types.ModelResult,
            **kwargs)
        return result.result

    def cancel_streaming_update(self, **kwargs) -> None:
        """Discard gradients and transaction state from an incomplete chunked update."""
        self._submit('cancel_streaming_update', model_types.AdapterRequest, None, **kwargs)

    # ── Data-plane forward family ──

    def forward_from_data_plane(
        self,
        inputs: DataRef | list[DataRef],
        *,
        input_field: str | None = None,
        kwarg_fields: dict[str, str] | None = None,
        **kwargs,
    ) -> model_types.ForwardResponse:
        """Execute forward using rows referenced from the server DataPlane."""
        return self._submit(
            'forward_from_data_plane',
            model_types.DataPlaneForwardRequest,
            model_types.ForwardResponse,
            input_refs=_data_refs(inputs),
            input_field=input_field,
            kwarg_fields=kwarg_fields or {},
            **kwargs)

    def forward_only_from_data_plane(
        self,
        inputs: DataRef | list[DataRef],
        *,
        input_field: str | None = None,
        kwarg_fields: dict[str, str] | None = None,
        output_ref: DataRef | None = None,
        output_fields: dict[str, str] | None = None,
        **kwargs,
    ) -> model_types.ForwardResponse | DataRef:
        """Execute forward-only using DataPlane rows and optionally append outputs."""
        result = self._submit(
            'forward_only_from_data_plane',
            model_types.DataPlaneForwardOnlyRequest,
            model_types.ForwardResponse,
            input_refs=_data_refs(inputs),
            input_field=input_field,
            kwarg_fields=kwarg_fields or {},
            output_ref=output_ref.model_dump() if output_ref is not None else None,
            output_fields=output_fields or {},
            **kwargs)
        if output_ref is not None:
            return DataRef(**result.result)
        return result

    def forward_backward_from_data_plane(
        self,
        inputs: DataRef | list[DataRef],
        *,
        input_field: str | None = None,
        kwarg_fields: dict[str, str] | None = None,
        **kwargs,
    ) -> model_types.ForwardBackwardResponse:
        """Execute forward/backward using rows referenced from the server DataPlane."""
        return self._submit(
            'forward_backward_from_data_plane',
            model_types.DataPlaneForwardRequest,
            model_types.ForwardBackwardResponse,
            input_refs=_data_refs(inputs),
            input_field=input_field,
            kwarg_fields=kwarg_fields or {},
            **kwargs)

    # ── Optimizer / scheduler steps ──

    def step(self, **kwargs) -> None:
        """Execute optimizer step."""
        self._submit('step', model_types.StepRequest, None, **kwargs)

    def zero_grad(self, **kwargs) -> None:
        """Zero out gradients."""
        self._submit('zero_grad', model_types.AdapterRequest, None, **kwargs)

    def lr_step(self, **kwargs) -> None:
        """Execute learning rate scheduler step."""
        self._submit('lr_step', model_types.LrStepRequest, None, **kwargs)

    def clip_grad_norm(self,
                       max_grad_norm: float = 1.0,
                       norm_type: int = 2,
                       **kwargs) -> model_types.ClipGradNormResponse:
        """Clip gradient norm."""
        return self._submit(
            'clip_grad_norm',
            model_types.ClipGradNormRequest,
            model_types.ClipGradNormResponse,
            max_grad_norm=max_grad_norm,
            norm_type=norm_type,
            **kwargs)

    def clip_grad_and_step(self,
                           max_grad_norm: float = 1.0,
                           norm_type: int = 2,
                           *,
                           return_metrics: bool = False,
                           **kwargs) -> model_types.CalculateMetricResponse | None:
        """Clip gradients and step, optionally consuming training metrics in the same task.

        With ``return_metrics=True`` the response matches ``calculate_metric(is_training=True)``.
        A metric failure can occur after the optimizer ran. Do not resubmit the step to retry metrics.
        """
        return self._submit(
            'clip_grad_and_step',
            model_types.ClipGradAndStepRequest,
            model_types.CalculateMetricResponse if return_metrics else None,
            return_metrics=None if return_metrics is False else return_metrics,
            max_grad_norm=max_grad_norm,
            norm_type=norm_type,
            **kwargs)

    # ── Plugin setters ──

    def set_loss(self, loss_cls: str, **kwargs) -> None:
        """Set the loss function."""
        self._submit('set_loss', model_types.SetLossRequest, None, loss_cls=loss_cls, **kwargs)

    def set_optimizer(self, optimizer_cls: str, **kwargs) -> None:
        """Set the optimizer."""
        self._submit('set_optimizer', model_types.SetOptimizerRequest, None, optimizer_cls=optimizer_cls, **kwargs)

    def set_lr_scheduler(self, scheduler_cls: str, **kwargs) -> None:
        """Set the learning rate scheduler."""
        self._submit('set_lr_scheduler', model_types.SetLrSchedulerRequest, None, scheduler_cls=scheduler_cls, **kwargs)

    def set_template(self, template_cls: str, **kwargs) -> None:
        """Set the template for data processing.

        ``model_id`` is not injected: the backend overrides it with its own tokenizer id;
        an explicit caller value still reaches the template constructor via passthrough.
        """
        self._submit('set_template', model_types.SetTemplateRequest, None, template_cls=template_cls, **kwargs)

    def set_processor(self, processor_cls: str, **kwargs) -> None:
        """Set the input processor."""
        self._submit('set_processor', model_types.SetProcessorRequest, None, processor_cls=processor_cls, **kwargs)

    def add_metric(self, metric_cls: str, is_training: bool | None = None, **kwargs) -> None:
        """Add a metric to the model."""
        self._submit(
            'add_metric', model_types.AddMetricRequest, None, metric_cls=metric_cls, is_training=is_training, **kwargs)

    def apply_patch(self, patch_cls: str, **kwargs) -> None:
        """Apply a patch to the model."""
        self._submit('apply_patch', model_types.ApplyPatchRequest, None, patch_cls=patch_cls, **kwargs)

    def calculate_metric(self, is_training: bool = True, **kwargs) -> model_types.CalculateMetricResponse:
        """Calculate metrics from model outputs."""
        return self._submit(
            'calculate_metric',
            model_types.CalculateMetricRequest,
            model_types.CalculateMetricResponse,
            is_training=is_training,
            **kwargs)

    def task_head_temperatures(self, **kwargs) -> model_types.TaskHeadTemperaturesResponse:
        """Read or replace the training handle's task-head temperatures; pass ``update``
        (global_temperature / kind_temperatures) to write, otherwise read."""
        return self._submit(
            'task_head_temperatures',
            model_types.TaskHeadTemperaturesRequest,
            model_types.TaskHeadTemperaturesResponse,
            **kwargs)

    # ── Checkpoint I/O ──

    def save(self, name: str | None = None, **kwargs) -> model_types.SaveResponse:
        """Save model checkpoint."""
        return self._submit('save', model_types.SaveRequest, model_types.SaveResponse, name=name, **kwargs)

    def save_tracked(self, name: str, *, on_outcome_unknown, **kwargs) -> model_types.SaveResponse:
        """Replay a lost save POST once using the same server task ID."""
        from uuid import uuid4

        return self._submit(
            'save', model_types.SaveRequest, model_types.SaveResponse, name=name,
            client_save_id=uuid4(), on_outcome_unknown=on_outcome_unknown, **kwargs)

    def load(self, name: str, **kwargs) -> None:
        """Load model checkpoint."""
        self._submit('load', model_types.LoadRequest, None, name=name, **kwargs)

    def resume_from_checkpoint(self, name: str, *, resume_only_model: bool = False, **kwargs) -> dict[str, Any]:
        """Resume weights (and optionally optimizer state) from a checkpoint."""
        progress = self._submit(
            'resume_from_checkpoint',
            model_types.ResumeFromCheckpointRequest,
            model_types.TrainingProgressResponse,
            name=name,
            resume_only_model=resume_only_model,
            **kwargs)
        return progress.result

    def upload_to_hub(
        self,
        checkpoint_dir: str,
        hub_model_id: str,
        hub_token: str | None = None,
        *,
        client_upload_id: str | None = None,
        on_progress: Callable[[UploadProgress], None] | None = None,
    ) -> model_types.UploadToHubResponse | None:
        """Upload model checkpoint to hub; blocks until finished, raising ``TaskFailedError`` on failure.

        Args:
            checkpoint_dir: The directory path of the checkpoint to upload.
            hub_model_id: The hub model id.
            hub_token: The hub token (optional).
            client_upload_id: Save a unique ID before submitting to reconnect
                after a client disconnect. Repeat the same call with that ID
                and the same checkpoint and destination while the task is retained.
                If the retained task failed, use a new ID to start a new upload.
            on_progress: Receive the latest upload snapshots on the calling thread.
                By default the SDK logs those snapshots.

        Returns the repository ID and immutable commit revision. Older servers
        that do not send a receipt return ``None``.
        """
        def log_progress(progress: UploadProgress) -> None:
            total = '?' if progress.total_bytes is None else progress.total_bytes
            logger.info('[upload_to_hub] %s: %d/%s bytes transferred, %d bytes committed',
                        progress.stage, progress.uploaded_bytes, total, progress.committed_bytes)

        logger.info('[upload_to_hub] submitting upload, waiting for completion...')
        result = self._submit(
            'upload_to_hub',
            model_types.UploadToHubRequest,
            None,
            on_progress=on_progress if on_progress is not None else log_progress,
            checkpoint_dir=checkpoint_dir,
            hub_model_id=hub_model_id,
            hub_token=hub_token,
            client_upload_id=client_upload_id)
        logger.info('[upload_to_hub] upload completed successfully.')
        return model_types.UploadToHubResponse.model_validate(result) if result is not None else None
