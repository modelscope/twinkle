# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from twinkle.loss import CrossEntropyLoss
from twinkle.model.micro_batch import MicroBatchConfig
from twinkle.model.optimizer_group import BaseOptimizerGroup
from twinkle.model.transformers.transformers import TransformersModel
from twinkle.processor import InputProcessor, PrecollatedBatch


def test_transformers_forward_backward_runs_shared_reference_before_policy():
    class ModelHarness:
        # Borrowed collaborators are ``staticmethod``s on ``TrainableModel``; re-wrap them or a
        # bare assignment binds ``self`` into the first parameter.
        _rollout_features = staticmethod(TransformersModel._rollout_features)
        resolve_output_frame_request = staticmethod(TransformersModel.resolve_output_frame_request)
        _detach_outputs = staticmethod(TransformersModel._detach_outputs)
        _capture_response_rows = staticmethod(TransformersModel._capture_response_rows)
        # The loop drives the update here rather than an engine, which is the path under test.
        strategy = SimpleNamespace(owns_update_step=lambda: False)

        _forward_backward_single = TransformersModel._forward_backward_single
        _forward_backward_micro_batch = TransformersModel._forward_backward_micro_batch
        _not_encoded = staticmethod(lambda inputs: False)

        def _get_default_group(self):
            return 'adapter'

        def __init__(self):
            self.calls = []
            self.loss_kwargs = {}
            self.ref_logps = object()
            self.optimizer_group = {'adapter': BaseOptimizerGroup(
                loss_instance=CrossEntropyLoss(),
                train_status=SimpleNamespace(loss_value=None, num_tokens=0.0),
            )}

        def forward_only(self, *, inputs, disable_lora, **kwargs):
            self.calls.append(('reference', disable_lora))
            return {'logps': self.ref_logps}

        def forward(self, *, inputs, **_kwargs):
            self.calls.append(('forward', inputs))
            return {}

        def calculate_loss(self, **kwargs):
            self.calls.append(('loss', None))
            self.loss_kwargs = kwargs
            self.optimizer_group['adapter'].train_status.loss_value = 2.0
            self.optimizer_group['adapter'].train_status.num_tokens += 1.0
            return 2.0

        def backward(self, **_kwargs):
            self.calls.append(('backward', None))

    model = ModelHarness()
    outputs = TransformersModel.forward_backward.__wrapped__(
        model,
        inputs=[{'input_ids': [1, 2]}],
        compute_reference=True,
    )

    assert [name for name, _ in model.calls] == ['reference', 'forward', 'loss', 'backward']
    assert outputs['loss'] == 2.0
    assert model.calls[0][1] is True
    assert model.loss_kwargs['ref_logps'] is model.ref_logps


def test_precollated_batches_remain_indivisible_micro_batches():
    inputs = [
        PrecollatedBatch(input_ids=[1, 2], labels=[-100, 2]),
        {
            'input_ids': [3],
            'labels': [3],
            PrecollatedBatch.marker: True,
        },
    ]
    loss = SimpleNamespace(
        micro_batch_kwargs=lambda kwargs, indices, total: {},
        micro_batch_scale=lambda inputs, indices: 1.0,
    )
    optimizer_config = SimpleNamespace(get_loss=lambda _key: loss, processor=InputProcessor())
    seen = []

    class Harness:
        _build_micro_batch_plan = TransformersModel._build_micro_batch_plan
        _forward_backward_micro_batches = TransformersModel._forward_backward_micro_batches

        def _forward_backward_micro_batch(self, *, inputs, **kwargs):
            seen.append(inputs)
            return {'loss': 1.0}

    outputs = Harness()._forward_backward_micro_batches(
        inputs=inputs,
        config=MicroBatchConfig(micro_batch_size=8),
        optimizer_config=optimizer_config,
        loss_key=None,
        loss_weight=1.0,
        global_normalizer=None,
        sync_gradients=True,
        increment_step=True,
    )

    assert seen == [[inputs[0]], [inputs[1]]]
    assert outputs['loss'] == 2.0
