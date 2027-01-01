# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
from types import SimpleNamespace

import pytest
import torch
from twinkle.loss.dpo import DPOLoss
from twinkle.model.megatron.megatron import MegatronModel
from twinkle.model.optimizer_group import BaseOptimizerGroup
from twinkle.model.transformers.transformers import OptimizerGroup, TransformersModel
from twinkle.processor import InputProcessor, make_precollated_batch, precollated_sample_counts


def _dp_sample_scale_worker(rank, init_file, output_dir):
    import json

    import torch.distributed as dist

    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        count = 4 if rank == 0 else 2
        inputs = [make_precollated_batch({}, count)]
        scales = sample_mean_micro_batch_scales(inputs, DPOLoss(reference_free=True), [[0]], dist.group.WORLD)
        with open(f'{output_dir}/rank{rank}.json', 'w') as handle:
            json.dump([float(scale) for scale in scales], handle)
    finally:
        dist.destroy_process_group()


def test_precollated_batches_remain_indivisible_micro_batches():
    inputs = [
        make_precollated_batch({
            'input_ids': [1, 2],
            'labels': [-100, 2]
        }, 2),
        {
            'input_ids': [3],
            'labels': [3],
            '__precollated__': True,
            '__sample_count__': 1,
        },
    ]
    optimizer_config = OptimizerGroup(loss_instance=DPOLoss(reference_free=True), processor=InputProcessor())
    seen = []

    class Harness:
        _forward_backward_single = TransformersModel._forward_backward_single
        _build_micro_batch_plan = TransformersModel._build_micro_batch_plan
        _forward_backward_micro_batches = TransformersModel._forward_backward_micro_batches
        _not_encoded = staticmethod(lambda inputs: False)

        def __init__(self):
            self.optimizer_group = {None: optimizer_config}

        def _get_default_group(self):
            return None

        def _forward_backward_micro_batch(self, *, inputs, **kwargs):
            seen.append(inputs)
            return {'loss': kwargs['loss_scale']}

    outputs = Harness()._forward_backward_single(
        inputs=inputs,
        loss_key=None,
        loss_weight=1.0,
        normalize_globally=False,
        sync_gradients=True,
        increment_step=True,
        micro_batch_size=None,
    )

    assert seen == [[inputs[0]], [inputs[1]]]
    assert outputs['loss'] == 1.0


def test_single_precollated_batch_uses_dp_sample_mean_scale(monkeypatch):
    from twinkle.model import micro_batch

    optimizer_config = OptimizerGroup(loss_instance=DPOLoss(reference_free=True), processor=InputProcessor())
    optimizer_config._ensure_dp_group = lambda: None
    optimizer_config._dp_group = object()
    monkeypatch.setattr(micro_batch.dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(micro_batch.dist, 'get_backend', lambda group: 'gloo')
    monkeypatch.setattr(micro_batch.dist, 'all_reduce', lambda tensor, op, group: tensor.fill_(6))
    seen = []

    class Harness:
        _forward_backward_single = TransformersModel._forward_backward_single
        _build_micro_batch_plan = TransformersModel._build_micro_batch_plan
        _forward_backward_micro_batches = TransformersModel._forward_backward_micro_batches
        _not_encoded = staticmethod(lambda inputs: False)

        def __init__(self):
            self.optimizer_group = {None: optimizer_config}

        def _get_default_group(self):
            return None

        def _forward_backward_micro_batch(self, *, inputs, **kwargs):
            seen.append(inputs)
            return {'loss': kwargs['loss_scale']}

    inputs = [make_precollated_batch({'input_ids': [1], 'labels': [1]}, 4)]

    outputs = Harness()._forward_backward_single(
        inputs=inputs,
        loss_key=None,
        loss_weight=1.0,
        normalize_globally=False,
        sync_gradients=True,
        increment_step=True,
        micro_batch_size=None,
    )

    assert seen == [inputs]
    assert outputs['loss'] == pytest.approx(4 / 3)


def test_precollate_rows_rejects_worker_micro_batching():
    processor = InputProcessor()

    with pytest.raises(ValueError, match='worker collation'):
        processor([{'input_ids': [1]}, {'input_ids': [2]}], stop_after='collate_fn', micro_batch_size=1)


def test_precollate_rows_counts_rows_after_worker_expansion():
    class ExpandingProcessor(InputProcessor):

        def prepare_inputs(self, inputs, **kwargs):
            return [row for group in inputs for row in group]

        def align_routed_experts(self, rows, **kwargs):
            return rows

        def collate_fn(self, rows, **kwargs):
            return {'rows': len(rows)}

    batch = ExpandingProcessor()([[{'id': 1}, {'id': 2}], [{'id': 3}, {'id': 4}]], stop_after='collate_fn')

    assert precollated_sample_counts([batch]) == [4]
    assert batch['rows'] == 4


@pytest.mark.parametrize('model_cls', [TransformersModel, MegatronModel])
@pytest.mark.parametrize('pending', [False, True])
def test_precollated_preference_rejection_preserves_transaction_state(model_cls, pending):
    group = BaseOptimizerGroup(loss_instance=DPOLoss(reference_free=True), pending_backward=pending)
    model = SimpleNamespace(
        optimizer_group={None: group},
        _get_default_group=lambda: None,
        _rollout_features=lambda inputs, kwargs, lift: (inputs, kwargs),
        resolve_output_frame_request=lambda kwargs: (None, None, None),
        _lazy_wrap_model=lambda: None,
        _lazy_finish_param_config=lambda: None,
        _not_encoded=lambda inputs: False,
        strategy=SimpleNamespace(ddp_config={}, uses_fsdp=lambda config: False),
    )
    inputs = [make_precollated_batch({'input_ids': [1], 'labels': [1]}, 1)]

    kwargs = {'forward_only': False} if model_cls is MegatronModel else {}
    with pytest.raises(NotImplementedError, match='single-RPC'):
        inspect.unwrap(model_cls.forward_backward)(model, inputs=inputs, finalize_gradients=pending, **kwargs)

    assert group.pending_backward is pending
    assert group.pending_failed is False


def test_precollated_preference_scales_use_global_dp_samples(monkeypatch):
    from twinkle.model import micro_batch
    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    monkeypatch.setattr(micro_batch.dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(micro_batch.dist, 'get_backend', lambda group: 'gloo')
    monkeypatch.setattr(micro_batch.dist, 'all_reduce', lambda tensor, op, group: tensor.fill_(6))
    loss = DPOLoss(reference_free=True)
    inputs = [make_precollated_batch({}, 4)]

    scales = sample_mean_micro_batch_scales(inputs, loss, [[0]], object())

    # DDP averages two ranks: 0.5 * (4/3 * loss0 + 2/3 * loss1) = (4*loss0 + 2*loss1) / 6.
    assert scales == [pytest.approx(4 / 3)]


def test_sample_mean_scales_match_global_samples_over_real_dp(tmp_path):
    import json

    import torch.multiprocessing as mp

    init_file = str(tmp_path / 'gloo-init')
    mp.spawn(_dp_sample_scale_worker, args=(init_file, str(tmp_path)), nprocs=2, join=True)
    scales = [json.loads((tmp_path / f'rank{rank}.json').read_text()) for rank in range(2)]

    assert scales == [[pytest.approx(4 / 3)], [pytest.approx(2 / 3)]]


def test_slice_loss_kwargs_unwraps_only_reference_logps():
    from twinkle.model.micro_batch import slice_loss_kwargs

    inputs = [make_precollated_batch({}, 2)]
    ref = torch.ones(2, 1)
    sliced = slice_loss_kwargs(DPOLoss(reference_free=True), inputs, {'ref_logps': [ref], 'label': [True]}, [[0]])

    assert sliced[0]['ref_logps'] is ref
    assert sliced[0]['label'] == [True]


def test_sample_mean_scales_use_plan_index_space_for_packed_groups():
    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    loss = DPOLoss(reference_free=True)
    inputs = [[{'labels': [1]}, {'labels': [2]}], [{'labels': [3]}, {'labels': [4]}]]
    scales = sample_mean_micro_batch_scales(inputs, loss, [[0, 1], [2, 3]], batch_size=4)
    assert scales == [pytest.approx(0.5), pytest.approx(0.5)]


def test_sample_mean_scales_do_not_pass_batch_size_to_other_losses():
    from twinkle.loss.cross_entropy import CrossEntropyLoss
    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    inputs = [{'labels': [1]}, {'labels': [2]}]
    with pytest.raises(ValueError, match='only supported for sample-mean losses'):
        sample_mean_micro_batch_scales(inputs, CrossEntropyLoss(), [[0], [1]], batch_size=4)
    assert sample_mean_micro_batch_scales(
        inputs, CrossEntropyLoss(), [[0], [1]], batch_size=2) == [pytest.approx(0.5), pytest.approx(0.5)]


def test_sample_mean_scales_reject_zero_count_before_division():
    from twinkle.model.micro_batch import sample_mean_micro_batch_scales

    loss = DPOLoss(reference_free=True)
    inputs = [{'__precollated__': True, '__sample_count__': 0}]
    with pytest.raises(ValueError, match='sample_count'):
        sample_mean_micro_batch_scales(inputs, loss, [[0]])


def test_precollated_transformers_defers_gdn_fields_to_actor():
    processor = InputProcessor(padding_free=True, framework='transformers')
    row = {'input_ids': [1, 2, 3, 4], 'labels': [1, 2, 3, 4], 'position_ids': [0, 1, 0, 1]}
    kwargs = {
        'hf_config': SimpleNamespace(_attn_implementation='flash_attention_2'),
        'gdn_padding_free_enabled': True,
        'enable_sp': False,
    }
    expected = processor([row], **kwargs)
    worker_batch = processor([row], stop_after='collate_fn')
    assert 'cu_seq_lens_q' not in worker_batch

    actual = processor([worker_batch], **kwargs)

    for key in ('cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k'):
        assert key in actual
        if torch.is_tensor(actual[key]):
            torch.testing.assert_close(actual[key], expected[key])
        else:
            assert actual[key] == expected[key]


def test_precollated_megatron_nonpacked_padding_matches_normal():
    processor = InputProcessor(framework='megatron', seq_align_to=8, padding_free=False)
    rows = [{
        'input_ids': [1, 2, 3],
        'labels': [1, 2, 3],
        'attention_mask': [1, 1, 1],
        'routed_experts': torch.ones(3, 2, 1),
    }, {
        'input_ids': [4, 5, 6, 7, 8],
        'labels': [4, 5, 6, 7, 8],
        'attention_mask': [1, 1, 1, 1, 1],
        'routed_experts': torch.ones(5, 2, 1),
    }]
    expected = processor(rows)[0]
    worker_batch = processor(rows, stop_after='collate_fn')
    padding_batch = dict(worker_batch)

    processor.pad_cp_batch([padding_batch])
    assert padding_batch['attention_mask'].shape == (2, 1, 8, 8)
    actual = processor([worker_batch])[0]

    assert actual.get('packed_seq_params') is None
    for key in ('input_ids', 'position_ids', 'routed_experts'):
        torch.testing.assert_close(actual[key], expected[key])


def test_precollated_megatron_defers_cp_padding_to_actor():
    worker = InputProcessor(framework='megatron', padding_free=True)
    rows = [{
        'input_ids': [1, 2, 3],
        'labels': [1, 2, 3],
    }, {
        'input_ids': [4, 5, 6, 7, 8],
        'labels': [4, 5, 6, 7, 8],
    }]
    batch = worker(rows, stop_after='collate_fn')
    assert batch['input_ids'].shape[-1] == 8

    mesh = SimpleNamespace(cp_world_size=2, cp_rank=0, tp_world_size=1, sequence_parallel=False)
    actor = InputProcessor(framework='megatron', padding_free=True, device_mesh=mesh)
    actor.device_mesh = mesh
    actual = actor([batch])[0]

    assert actual['packed_seq_params'].cu_seqlens_q.tolist() == [0, 4, 12]
    assert actual['input_ids'].shape[-1] == 6
    torch.testing.assert_close(actual['labels'][0].cpu(), torch.tensor([1, -100, 4, 5, -100, -100]))


@pytest.mark.parametrize('padding_free,attn_impl,packed,expect_raise', [
    (True, 'sdpa', True, True),            # A3: packed GDN+SDPA cannot isolate sequences -> raise
    (False, 'sdpa', False, False),         # A4: non-packed GDN+SDPA is legal (fix3b gates on packing)
    (True, 'flash_attention_2', True, False),  # A5: packed GDN+FA2 is supported -> no raise
])
def test_gdn_varlen_guard_gates_on_padding_free(padding_free, attn_impl, packed, expect_raise):
    processor = InputProcessor(padding_free=padding_free, framework='transformers')
    pos = [0, 1, 0, 1] if packed else [0, 1, 2, 3]
    row = {'input_ids': [1, 2, 3, 4], 'labels': [1, 2, 3, 4], 'position_ids': torch.tensor([pos])}
    kwargs = {'hf_config': SimpleNamespace(_attn_implementation=attn_impl),
              'gdn_padding_free_enabled': True, 'enable_sp': False}
    if expect_raise:
        with pytest.raises(RuntimeError, match='FlashAttention'):
            processor.prepare_padding_free_varlen_args([row], **kwargs)
    else:
        out = processor.prepare_padding_free_varlen_args([row], **kwargs)
        assert isinstance(out, list) and len(out) == 1
        if attn_impl == 'sdpa':
            assert 'cu_seq_lens_q' not in out[0]


def test_gdn_guard_reverse_ungated_raises_on_nonpacked(monkeypatch):
    # Reverse control for fix3b: revert the guard's padding_free gating (the HEAD pre-fix form) and
    # prove the legal non-packed A4 scenario turns red. Fails EXIT=2-style if the control is not installed.
    import inspect
    import textwrap

    from twinkle.processor.base import transformers_accepts_fa_varlen_kwargs
    from twinkle.utils.transformers_utils import is_flash_attention_implementation

    src = inspect.getsource(InputProcessor.prepare_padding_free_varlen_args)
    buggy_src = src.replace('if is_gdn and not supported and padding_free:', 'if is_gdn and not supported:')
    assert buggy_src != src, 'reverse control not installed: fix3b gating absent from source'
    ns = {'torch': torch, 'is_flash_attention_implementation': is_flash_attention_implementation,
          'transformers_accepts_fa_varlen_kwargs': transformers_accepts_fa_varlen_kwargs}
    exec('from __future__ import annotations\n' + textwrap.dedent(buggy_src), ns)
    buggy = ns['prepare_padding_free_varlen_args']
    monkeypatch.setattr(InputProcessor, 'prepare_padding_free_varlen_args', buggy)
    assert InputProcessor.prepare_padding_free_varlen_args is buggy, 'reverse control not active'

    processor = InputProcessor(padding_free=False, framework='transformers')
    row = {'input_ids': [1, 2, 3, 4], 'labels': [1, 2, 3, 4], 'position_ids': torch.tensor([[0, 1, 2, 3]])}
    kwargs = {'hf_config': SimpleNamespace(_attn_implementation='sdpa'),
              'gdn_padding_free_enabled': True, 'enable_sp': False}
    with pytest.raises(RuntimeError, match='FlashAttention'):
        processor.prepare_padding_free_varlen_args([row], **kwargs)


def test_rollout_features_keep_family_payload():
    # The model view is FEATURE_KEYS plus the family payload the template staged (decision_meta,
    # target_probs). A text-only whitelist would drop that payload before collate reads it.
    from twinkle.model.base import TrainableModel
    row = {
        'response_token_ids': [1, 2],
        'input_ids': [1, 2, 3],
        'attention_mask': [1, 1, 1],
        'decision_meta': {'route': 'expert'},
        'target_probs': [0.5, 0.5],
        'messages': [],
        '_private': 1,
    }
    features, kwargs = TrainableModel._rollout_features([row], {}, lift=False)
    assert kwargs == {}
    kept = features[0]
    assert kept['decision_meta'] == {'route': 'expert'}
    assert kept['target_probs'] == [0.5, 0.5]
    assert kept['input_ids'] == [1, 2, 3]
    # Trajectory metadata and private keys stay out of the model view.
    assert 'response_token_ids' not in kept
    assert 'messages' not in kept
    assert '_private' not in kept
