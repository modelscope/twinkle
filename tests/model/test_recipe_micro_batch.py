# Copyright (c) ModelScope Contributors. All rights reserved.

import inspect
import sys
from contextlib import nullcontext
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch
from twinkle.loss.chunked_cross_entropy import ChunkedCrossEntropyLoss
from twinkle.loss.cross_entropy import CrossEntropyLoss
from twinkle.loss.dpo import DPOLoss
from twinkle.loss.gkd import GKDLoss
from twinkle.loss.liger_fused_linear_cross_entropy import (
    LigerFusedLinearCrossEntropyLoss,
)
from twinkle.loss.reward import RewardLoss
from twinkle.loss.seq_cls import SeqClsLoss
from twinkle.model.megatron.megatron import MegatronModel
from twinkle.model.transformers.transformers import TransformersModel
from twinkle.processor import is_precollated_batch, make_precollated_batch

from .test_grpo_micro_batch import TrainingHarness, data


class Harness(TrainingHarness):
    def forward(self, *, inputs, **kwargs):
        super().forward(inputs=inputs, **kwargs)
        status = self.optimizer_group["default"].train_status
        scores = status.outputs["logps"]
        loss = self.optimizer_group["default"].loss_instance
        if isinstance(loss, RewardLoss):
            status.outputs["logits"] = scores[:, :1]
        elif isinstance(loss, SeqClsLoss):
            status.inputs["labels"] = torch.tensor([row["input_ids"][0] % 2 for row in inputs])
            status.outputs["logits"] = torch.cat([scores[:, :1], -scores[:, :1]], dim=-1)
        else:
            status.outputs["logits"] = torch.stack([scores, -scores], dim=-1)
        status.outputs["values"] = scores
        return dict(status.outputs)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DPOLoss(reference_free=True),
        RewardLoss,
        lambda: SeqClsLoss(problem_type="single_label_classification", num_labels=2),
    ],
)
def test_sample_mean_losses_match_whole_batch_with_a_short_micro_batch(factory):
    baseline, internal = Harness(factory()), Harness(factory())
    rows = data()[:6]
    baseline.run(rows)
    internal.run(rows, micro_batch_size=4)
    torch.testing.assert_close(internal.normalized_gradient(), baseline.normalized_gradient())


@pytest.mark.parametrize("factory", [GKDLoss, LigerFusedLinearCrossEntropyLoss])
def test_token_losses_match_explicit_fixed_micro_batches(factory):
    baseline, internal = Harness(factory()), Harness(factory())
    rows = data()[:6]
    for start in range(0, len(rows), 2):
        micro = rows[start : start + 2]
        kwargs = {
            "old_values": [[0.0] * len(row["labels"]) for row in micro],
            "returns": [[0.2] * len(row["labels"]) for row in micro],
            "teacher_logits": torch.zeros(len(micro), max(len(row["labels"]) for row in micro), 2),
        }
        baseline.run(micro, **kwargs)
    internal.run(
        rows,
        micro_batch_size=2,
        old_values=[[0.0] * len(row["labels"]) for row in rows],
        returns=[[0.2] * len(row["labels"]) for row in rows],
        teacher_logits=torch.zeros(len(rows), max(len(row["labels"]) for row in rows), 2),
    )
    torch.testing.assert_close(internal.normalized_gradient(), baseline.normalized_gradient())


@pytest.mark.parametrize("factory", [
    CrossEntropyLoss,
    lambda **kwargs: ChunkedCrossEntropyLoss(chunk_size=4, **kwargs),
    LigerFusedLinearCrossEntropyLoss,
])
def test_cross_entropy_counts_tokens_inside_packing_units(factory):
    rows = [[{"labels": [-100, 1]}, {"labels": [1, 2]}], [{"labels": [1]}]]
    assert factory(reduction="mean").micro_batch_scale(rows, [0]) == pytest.approx(3 / 4)
    assert factory(reduction="sum").batch_normalizer(rows) == 4


@pytest.mark.parametrize('task, num_samples, micro_batch_size, forward_only', [
    ('seq_cls', 5, 2, False),
    ('seq_cls', 4, 2, False),
    ('causal_lm', 6, None, False),
    ('causal_lm', 8, 4, False),
    ('causal_lm', 6, 4, False),
    ('causal_lm', 1, 1, True),
    ('causal_lm', 6, 'precollated', False),
    ('causal_lm_sum', 6, 'precollated', False),
    ('causal_lm_mean', 6, 'precollated', False),
])
def test_native_megatron_mean_losses_keep_existing_micro_batch_reduction(
    monkeypatch, task, num_samples, micro_batch_size, forward_only,
):
    """Keep native micro-batch means equally weighted, including a short final micro-batch."""
    from twinkle.model.megatron.megatron import MegatronModel
    from twinkle.model.optimizer_group import BaseOptimizerGroup, TrainStatus
    from twinkle.processor import InputProcessor

    from twinkle import Platform

    class Processor(InputProcessor):
        def __call__(self, rows, *, micro_batch_size, **kwargs):
            if rows and all(is_precollated_batch(row) for row in rows):
                return [{
                    "input_ids": torch.tensor(row["input_ids"]),
                    "labels": torch.tensor(row["labels"]),
                } for row in rows]
            return [
                {
                    "input_ids": torch.tensor([row["input_ids"] for row in rows[start : start + micro_batch_size]]),
                    "labels": torch.tensor([row["labels"] for row in rows[start : start + micro_batch_size]]),
                }
                for start in range(0, len(rows), micro_batch_size)
            ]

        def postprocess_tensor_cp(self, value, **kwargs):
            return value

        def unpack_inputs(self, inputs, **kwargs):
            return inputs

        def unpack_packed_sequences(self, inputs, outputs=None, task='causal_lm'):
            # The megatron forward seam forwards task= to the unpack hook.
            return inputs, outputs

    class Chunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.12, dtype=torch.float64))
            self.config, self.vp_stage = SimpleNamespace(), None
            self.seen_labels = None

        def forward(self, input_ids, labels=None):
            self.seen_labels = labels
            scores = input_ids * self.weight
            logits = torch.stack([scores, -scores], dim=-1)
            if labels is None:
                return logits
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, 2), labels.reshape(-1), ignore_index=-100, reduction='none').reshape_as(labels)

    def schedule(*, forward_step_func, data_iterator, model, num_microbatches, **kwargs):
        losses, reports, counts = [], [], []
        for _ in range(num_microbatches):
            output, calculate = forward_step_func(data_iterator, model[0])
            loss, count, report = calculate(output)
            losses.append(loss)
            counts.append(count)
            reports.append(report)
        if not kwargs['forward_only']:
            (sum(losses) / sum(counts)).backward()
        return reports

    core = ModuleType("megatron.core")
    core.parallel_state = SimpleNamespace(
        is_pipeline_last_stage=lambda *args: True,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_world_size=lambda: 1,
        # forward_backward reads the DP group before checking its size (DP-count equalization
        # seam); a faithful single-rank group answers dist.get_world_size(group) == 1.
        get_data_parallel_group=lambda with_context_parallel=False: SimpleNamespace(size=lambda: 1),
    )
    pipeline = ModuleType("megatron.core.pipeline_parallel")
    pipeline.get_forward_backward_func = lambda: schedule
    monkeypatch.setitem(sys.modules, "megatron", ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.pipeline_parallel", pipeline)
    monkeypatch.setattr(Platform, "get_local_device", lambda: torch.device("cpu"))
    if task == 'seq_cls':
        loss_fn = SeqClsLoss(problem_type="single_label_classification", num_labels=2)
    elif task == 'causal_lm_sum':
        loss_fn = CrossEntropyLoss(reduction='sum')
    elif task == 'causal_lm_mean':
        loss_fn = CrossEntropyLoss(reduction='mean')
    else:
        loss_fn = DPOLoss(reference_free=True)
    baseline, internal = Chunk(), Chunk()
    rows = [{"input_ids": [index + 1], "labels": index % 2 if task == 'seq_cls' else [1]}
             for index in range(num_samples)]
    precollated = micro_batch_size == 'precollated'
    micro_groups = [rows[:4], rows[4:]] if precollated else None
    model_inputs = [
        make_precollated_batch({
            'input_ids': [row['input_ids'] for row in group],
            'labels': [row['labels'] for row in group],
        }, len(group)) for group in micro_groups
    ] if precollated else rows
    effective_micro_batch_size = 1 if precollated else (micro_batch_size or 2)
    losses = []
    if not forward_only:
        groups = micro_groups if precollated else [
            rows[start:start + effective_micro_batch_size]
            for start in range(0, len(rows), effective_micro_batch_size)
        ]
        for micro in groups:
            ids = torch.tensor([row["input_ids"] for row in micro])
            logits = baseline(ids)
            if task == 'seq_cls':
                logits = logits[:, -1]
            losses.append(loss_fn(
                {"labels": torch.tensor([row["labels"] for row in micro])}, {"logits": logits})["loss"])
        if task == 'causal_lm_sum':
            expected = sum(losses) / len(rows)
        elif task == 'causal_lm_mean':
            expected = torch.stack(losses).mean()
        elif precollated or loss_fn.sample_mean_micro_batches:
            weights = [len(group) for group in groups]
            expected = sum(loss * weight for loss, weight in zip(losses, weights)) / sum(weights)
        else:
            expected = torch.stack(losses).mean()
        expected.backward()
    group = BaseOptimizerGroup(
        loss_instance=loss_fn, processor=Processor(), train_status=TrainStatus(), eval_status=TrainStatus())
    runtime = SimpleNamespace(
        _lazy_wrap_model=lambda: None,
        _lazy_finish_param_config=lambda: None,
        _get_default_group=lambda: "default",
        _not_encoded=lambda inputs: False,
        _rollout_features=MegatronModel._rollout_features,
        _router_replay_enabled=False,
        _fused_log_probs=False,
        _maybe_apply_router_replay=lambda: None,
        _mtp=SimpleNamespace(note_num_microbatches=lambda count: None),
        _mtp_training_enabled=lambda **kwargs: False,
        optimizer_group={"default": group},
        model=[internal],
        device_mesh=SimpleNamespace(cp_world_size=1, tp_world_size=1, vpp_size=1),
        variable_seq_lengths=False,
        strategy=SimpleNamespace(
            sequence_parallel=False,
            unwrap_model=lambda model: model,
            transactional_grad_schedule=lambda *args, **kwargs: nullcontext(),
            reduce_loss=lambda loss, count, logits, logps, compensate_cp=True: (
                loss, count, {
                    "loss": loss.detach(),
                    "logps": logps.detach() if logps is not None else None,
                    "num_tokens": count,
                }
            ),
        ),
    )
    runtime._before_backward_schedule = MethodType(MegatronModel._before_backward_schedule, runtime)
    runtime._distributed_training_scope = MethodType(MegatronModel._distributed_training_scope, runtime)
    kwargs = {}
    if precollated:
        kwargs['ref_logps'] = [torch.zeros(len(group), 1) for group in micro_groups]
    result = inspect.unwrap(MegatronModel.forward_backward)(
        runtime, inputs=model_inputs, micro_batch_size=None if precollated else micro_batch_size,
        task='causal_lm' if task.startswith('causal_lm_') else task, forward_only=forward_only,
        compute_loss=not forward_only, **kwargs)
    if forward_only:
        assert internal.seen_labels is None
        expected_logps = torch.log_softmax(torch.tensor([0.12, -0.12], dtype=torch.float64), dim=-1)[1]
        torch.testing.assert_close(result["logps"], expected_logps.reshape(1, 1))
        assert result["logits"] is None
    else:
        torch.testing.assert_close(internal.weight.grad, baseline.weight.grad)
        expected_reported = sum(losses) if task == 'causal_lm_sum' else expected
        assert result["loss"] == pytest.approx(expected_reported.item())


def test_tensor_dict_merges_vocab_parallel_rows():
    from twinkle.infra.collectors import tensor_dict
    from twinkle.utils.vocab_parallel import VocabParallelRow

    rows0 = [torch.ones(2, 4), torch.ones(1, 4)]
    rows1 = [torch.zeros(2, 4), torch.zeros(1, 4)]
    outputs = [
        {
            'logits': rows0,
            'field_frames': {'logits': 'response'},
            '_vocab_parallel_logits': {'field': 'logits', 'tp_rank': 0, 'tp_size': 2, 'dp_rank': 0},
        },
        {
            'logits': rows1,
            'field_frames': {'logits': 'response'},
            '_vocab_parallel_logits': {'field': 'logits', 'tp_rank': 1, 'tp_size': 2, 'dp_rank': 0},
        },
    ]
    mesh = SimpleNamespace(
        world_size=2,
        get_collect_ranks=lambda: [0],
        get_data_rank_from_global_rank=lambda rank: 0,
    )
    result = tensor_dict(outputs, mesh)
    assert '_vocab_parallel_logits' not in result
    assert len(result['logits']) == 2
    assert all(isinstance(row, VocabParallelRow) and row.tp_size == 2 for row in result['logits'])
    assert torch.equal(result['logits'][0].local(0), rows0[0])
    assert torch.equal(result['logits'][0].local(1), rows1[0])
    assert torch.equal(result['logits'][1].local(1), rows1[1])


def test_megatron_gkd_vocab_parallel_training_skips_full_vocab_gather(monkeypatch):
    from twinkle import Platform
    from twinkle.loss import GKDLoss
    from twinkle.model.megatron import megatron as megatron_module
    from twinkle.model.megatron.megatron import MegatronModel
    from twinkle.model.optimizer_group import BaseOptimizerGroup, TrainStatus
    from twinkle.processor import InputProcessor

    seen = []

    class SpyGKD(GKDLoss):
        require_logps = False

        def __call__(self, inputs, outputs, **kwargs):
            seen.append((tuple(outputs['logits'].shape), kwargs.get('_vocab_parallel_logits')))
            return {'loss': outputs['logits'].sum() * 0.0, 'num_tokens': torch.tensor(1)}

    class Processor(InputProcessor):

        def __call__(self, rows, *, micro_batch_size, **kwargs):
            return [{
                'input_ids': torch.tensor([row['input_ids'] for row in rows[start:start + micro_batch_size]]),
                'labels': torch.tensor([row['labels'] for row in rows[start:start + micro_batch_size]]),
            } for start in range(0, len(rows), micro_batch_size)]

        def postprocess_tensor_cp(self, value, **kwargs):
            return value

        def unpack_inputs(self, inputs, **kwargs):
            return inputs

        def unpack_packed_sequences(self, inputs, outputs=None, task='causal_lm'):
            return inputs, outputs

    class Chunk(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.12, dtype=torch.float64))
            self.config, self.vp_stage = SimpleNamespace(), None

        def forward(self, input_ids):
            scores = input_ids * self.weight
            return torch.stack([scores, -scores, scores * 0.5, -scores * 0.5], dim=-1)

    def schedule(*, forward_step_func, data_iterator, model, num_microbatches, **kwargs):
        reports = []
        for _ in range(num_microbatches):
            output, calculate = forward_step_func(data_iterator, model[0])
            loss, count, report = calculate(output)
            reports.append(report)
            if not kwargs['forward_only']:
                loss.backward()
        return reports

    core = ModuleType('megatron.core')
    core.parallel_state = SimpleNamespace(
        is_pipeline_last_stage=lambda *args: True,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        get_data_parallel_group=lambda with_context_parallel=False: SimpleNamespace(size=lambda: 1),
    )
    pipeline = ModuleType('megatron.core.pipeline_parallel')
    pipeline.get_forward_backward_func = lambda: schedule
    monkeypatch.setitem(sys.modules, 'megatron', ModuleType('megatron'))
    monkeypatch.setitem(sys.modules, 'megatron.core', core)
    monkeypatch.setitem(sys.modules, 'megatron.core.pipeline_parallel', pipeline)
    monkeypatch.setattr(Platform, 'get_local_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(megatron_module, '_gather_vocab_parallel', lambda tensor: (_ for _ in ()).throw(
        AssertionError('vocab-parallel GKD training must not gather full logits')))

    group = BaseOptimizerGroup(
        loss_instance=SpyGKD(beta=0.5), processor=Processor(), train_status=TrainStatus(), eval_status=TrainStatus())
    runtime = SimpleNamespace(
        _lazy_wrap_model=lambda: None,
        _lazy_finish_param_config=lambda: None,
        _get_default_group=lambda: 'default',
        _not_encoded=lambda inputs: False,
        _rollout_features=MegatronModel._rollout_features,
        _router_replay_enabled=False,
        _fused_log_probs=False,
        _maybe_apply_router_replay=lambda: None,
        _mtp=SimpleNamespace(note_num_microbatches=lambda count: None),
        _mtp_training_enabled=lambda **kwargs: False,
        optimizer_group={'default': group},
        model=[Chunk()],
        device_mesh=SimpleNamespace(cp_world_size=1, tp_world_size=2, vpp_size=1),
        variable_seq_lengths=False,
        strategy=SimpleNamespace(
            sequence_parallel=False,
            unwrap_model=lambda model: model,
            transactional_grad_schedule=lambda *args, **kwargs: nullcontext(),
            reduce_loss=lambda loss, count, logits, logps, compensate_cp=True: (loss, count, {
                'loss': loss.detach(),
                'logits': logits.detach() if logits is not None else None,
                'logps': logps.detach() if logps is not None else None,
                'num_tokens': count,
            }),
        ),
    )
    runtime._before_backward_schedule = MethodType(MegatronModel._before_backward_schedule, runtime)
    runtime._distributed_training_scope = MethodType(MegatronModel._distributed_training_scope, runtime)
    result = inspect.unwrap(MegatronModel.forward_backward)(
        runtime,
        inputs=[{
            'input_ids': [1, 2, 3],
            'labels': [0, 1, 2]
        }],
        micro_batch_size=1,
        task='causal_lm',
        forward_only=False,
        compute_loss=True)
    assert seen == [((1, 3, 4), True)]
    assert 'loss' in result
