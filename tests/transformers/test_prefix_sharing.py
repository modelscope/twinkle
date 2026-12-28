# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from twinkle.model.transformers.prefix_sharing import _SharedLogProbs, pack_shared_prefix, plan_supervised_logits


def test_prefix_layout_tracks_layers_across_fsdp_input_casts():
    from torch.distributed.utils import _apply_to_tensors

    from twinkle.model.transformers.prefix_varlen import PrefixLayout

    idx = torch.tensor([0])
    layout = PrefixLayout([1], [], idx, idx, (1,), (1,), idx, idx)
    text = SimpleNamespace(layer_types=['full_attention', 'linear_attention'])
    for kind in text.layer_types:
        copied = _apply_to_tensors(lambda x: x, layout)
        copied.seen.add((kind, 1))
    layout.verify(text)
    fresh = PrefixLayout([1], [], idx, idx, (1,), (1,), idx, idx)
    with pytest.raises(RuntimeError, match='full_attention'):
        fresh.verify(text)


def test_llama_shared_prefix_preserves_logits_and_gradients():
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, attn_implementation='sdpa')
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).train()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 9, 0]])
    inputs = {'input_ids': tokens, 'attention_mask': tokens.ne(0)}
    packed = pack_shared_prefix(inputs, config)
    assert packed is not None
    assert packed.inputs['input_ids'].shape == (1, 10)
    assert not packed.inputs['attention_mask'][0, 0, 8, 6]
    assert packed.inputs['attention_mask'][0, 0, 8, 5]

    # Supervise distinct targets at the fork and continue through both suffixes.
    labels = torch.zeros_like(tokens)
    labels[:, 5:7] = tokens[:, 6:]
    loss_mask = torch.zeros_like(tokens, dtype=torch.bool)
    loss_mask[:, 5:7] = inputs['attention_mask'][:, 6:]

    reference = model(**inputs, use_cache=False).logits
    packed_logits = model(**packed.inputs).logits
    shared = packed.restore_logits(packed_logits)
    torch.testing.assert_close(reference[inputs['attention_mask']], shared[inputs['attention_mask']])
    reference_logps = reference.log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    shared_logps = packed.selected_logps(packed_logits, labels)
    torch.testing.assert_close(reference_logps[loss_mask], shared_logps[loss_mask])
    params = tuple(model.parameters())
    for expected, actual in zip(
        torch.autograd.grad(-reference_logps[loss_mask].mean(), params),
        torch.autograd.grad(-shared_logps[loss_mask].mean(), params),
    ):
        torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-6)


def test_adjacent_groups_with_distinct_forks_and_padding():
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, attn_implementation='sdpa')
    torch.manual_seed(2)
    model = LlamaForCausalLM(config).train()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8],
                           [1, 2, 3, 4, 5, 6, 9, 0],
                           [1, 3, 4, 5, 6, 7, 8, 9],
                           [1, 3, 4, 5, 6, 7, 8, 10],
                           [1, 3, 4, 5, 6, 7, 8, 11]])
    valid = tokens.ne(0)
    inputs = dict(input_ids=tokens, attention_mask=valid)
    packed = pack_shared_prefix(inputs, config)
    assert packed.inputs['input_ids'].shape == (2, 10)
    torch.testing.assert_close(packed.inputs['input_ids'].flatten()[packed.restore_indices], tokens)
    labels = torch.full_like(tokens, -100)
    labels[:2, 5] = tokens[:2, 6]
    labels[2:, 6] = tokens[2:, 7]
    plan = plan_supervised_logits(labels, packed)
    assert plan.positions.tolist() == [5, 6]
    reference = model(**inputs, use_cache=False).logits
    restored = packed.restore_logits(model(**packed.inputs).logits)
    torch.testing.assert_close(restored[valid], reference[valid])
    projected = model(**packed.inputs, logits_to_keep=plan.positions).logits
    mask = labels.ne(-100)
    actual = plan.logps(projected, labels)[mask]
    expected = reference[mask].log_softmax(-1).gather(1, labels[mask].unsqueeze(1)).squeeze(1)
    torch.testing.assert_close(actual, expected)
    params = tuple(model.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual.mean(), params),
                               torch.autograd.grad(expected.mean(), params), atol=1e-6, rtol=1e-4)


def test_shared_logps_sum_gradients_for_repeated_rows_and_labels():
    rows = torch.tensor([0, 1, 2, 0, 1, 3, 0, 1, 4])
    labels = torch.tensor([3, 2, 1, 4, 2, 0, 4, 5, 4])
    weights = torch.linspace(-1.0, 1.0, len(labels))
    torch.manual_seed(3)
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(6, 8).to(dtype).requires_grad_()
        reference = logits.float().log_softmax(-1)[rows, labels]
        actual = _SharedLogProbs.apply(logits, rows, labels, torch.float32, 2)
        torch.testing.assert_close(actual, reference)
        expected_grad, = torch.autograd.grad((reference * weights).sum(), logits)
        actual_grad, = torch.autograd.grad((actual * weights).sum(), logits)
        torch.testing.assert_close(actual_grad, expected_grad)


def test_packed_supervised_projection_matches_full_logits():
    config = LlamaConfig(attn_implementation='sdpa')
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 9, 0]])
    prefix = pack_shared_prefix({'input_ids': tokens}, config)
    labels = torch.full_like(tokens, -100)
    assert plan_supervised_logits(labels, prefix) is None
    labels[0, 5:7] = torch.tensor([7, 8])
    labels[1, 5] = 9
    mask = labels.ne(-100)
    logits = torch.randn(1, 10, 11, requires_grad=True)
    plan = plan_supervised_logits(labels, prefix)
    assert plan.positions.tolist() == [5, 6]
    actual = plan.logps(logits[:, plan.positions], labels)
    expected = prefix.restore_logits(logits).log_softmax(-1)[mask].gather(
        -1, labels[mask].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(actual[mask], expected)
    assert actual[~mask].eq(0).all()
    actual_grad, = torch.autograd.grad(actual.sum(), logits)
    expected_grad, = torch.autograd.grad(expected.sum(), logits)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_qwen_vl_shares_text_before_two_images():
    config = Qwen2_5_VLConfig(
        vision_start_token_id=20,
        image_token_id=21,
        text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1,
                         rope_scaling=dict(rope_type='default', mrope_section=[2, 1, 1])),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=2,
                           spatial_merge_size=1, temporal_patch_size=1, window_size=4,
                           out_hidden_size=16, fullatt_block_indexes=[0]),
        attn_implementation='sdpa',
    )
    torch.manual_seed(1)
    model = Qwen2_5_VLForConditionalGeneration(config).train()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 20, 21, 8], [1, 2, 3, 4, 5, 6, 7, 20, 21, 9]])
    positions = torch.arange(10).expand(3, 2, -1)
    pixels = torch.randn(2, 12)
    inputs = {'input_ids': tokens, 'position_ids': positions, 'pixel_values': pixels,
              'image_grid_thw': torch.ones(2, 3, dtype=torch.long)}
    packed = pack_shared_prefix(inputs, config)
    assert packed is not None
    assert packed.inputs['pixel_values'] is pixels
    assert packed.inputs['position_ids'].shape == (3, 1, 13)
    assert packed.inputs['input_ids'].eq(config.image_token_id).sum() == 2
    torch.testing.assert_close(packed.inputs['position_ids'][:, 0, packed.restore_indices], positions)
    reference = model(**inputs, use_cache=False).logits
    shared = packed.restore_logits(model(**packed.inputs).logits)
    torch.testing.assert_close(reference, shared)
    params = tuple(model.parameters())
    for expected, actual in zip(
        torch.autograd.grad(reference.square().mean(), params), torch.autograd.grad(shared.square().mean(), params)
    ):
        torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-6)


def test_prefix_sharing_falls_back_on_incompatible_inputs():
    config = LlamaConfig(attn_implementation='sdpa')
    tokens = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    assert pack_shared_prefix({'input_ids': tokens, 'position_ids': torch.tensor([[0, 1, 0, 1]] * 2)},
                              config) is None
    assert pack_shared_prefix({'input_ids': tokens, 'attention_mask': torch.tensor([[0, 1, 1, 1]] * 2)},
                              config) is None
    assert pack_shared_prefix({'input_ids': tokens, 'cu_seq_lens_q': torch.tensor([0, 4, 8])}, config) is None
    config.attention_dropout = 0.1
    assert pack_shared_prefix({'input_ids': tokens}, config) is None


def test_qwen35_text_with_template_position_axes_and_padding():
    text = SimpleNamespace(_attn_implementation='sdpa', layer_types=['linear_attention', 'full_attention'])
    config = SimpleNamespace(model_type='qwen3_5', get_text_config=lambda: text, image_token_id=12)
    prefix = torch.ones(96, dtype=torch.long)
    tokens = torch.stack([torch.cat((prefix, torch.tensor(tail))) for tail in ([2, 3, 4], [5, 6, 0])])
    mask = tokens.ne(0)
    positions = torch.arange(99).expand(4, 2, -1).clone()
    positions[:, 1, -1] = -1
    media_types = torch.zeros_like(tokens)
    inputs = dict(input_ids=tokens, attention_mask=mask, position_ids=positions, mm_token_type_ids=media_types)
    packed = pack_shared_prefix(inputs, config, shared_gdn=True)
    assert packed is not None
    assert packed.inputs['twinkle_shared_prefix_layout'] == (64, 2)
    assert packed.inputs['input_ids'].shape == (1, 134)
    torch.testing.assert_close(packed.inputs['position_ids'][:, 0, packed.restore_indices], positions)
    media_types[1, -2] = 1
    assert pack_shared_prefix(inputs, config, shared_gdn=True) is None


def test_embedding_template_preserves_shared_prefix_layout():
    from twinkle.template.base import Template
    from twinkle.utils.torch_utils import to_device

    class TextModel(torch.nn.Embedding):

        def forward(self, input_ids=None, position_ids=None, **kwargs):
            return super().forward(input_ids)

    model = TextModel(8, 4)
    template = SimpleNamespace(is_multimodal=True, _post_encode=lambda module, inputs: {
        'inputs_embeds': module(inputs['input_ids']),
    })
    kwargs = {
        'input_ids': torch.tensor([[1, 2, 3]]),
        'position_ids': torch.tensor([[0, 1, 2]]),
        'twinkle_shared_prefix_layout': (1, 2),
        'logits_to_keep': torch.tensor([1, 2]),
        'use_cache': False,
    }
    _, forwarded = Template.pre_forward_hook(template, model, (), kwargs)
    assert 'input_ids' not in forwarded
    assert forwarded['inputs_embeds'].shape == (1, 3, 4)
    for name in ('position_ids', 'logits_to_keep'):
        torch.testing.assert_close(forwarded[name], to_device(kwargs[name], model.weight.device))
    assert forwarded['twinkle_shared_prefix_layout'] == (1, 2)
    assert forwarded['use_cache'] is False


def test_qwen35_shared_prefix_with_gdn_and_checkpointing(monkeypatch):
    import inspect

    qwen = pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5')
    from twinkle.patch.gdn_padding_free import GatedDeltaNetPaddingFreePatch
    from twinkle.patch.gdn_shared_prefix import supports_shared_gdn

    config = qwen.Qwen3_5TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=2, layer_types=['linear_attention', 'full_attention'],
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                   linear_num_key_heads=1, linear_num_value_heads=2,
                                   linear_key_head_dim=8, linear_value_head_dim=8,
                                   attn_implementation='sdpa')
    torch.manual_seed(4)
    def cpu_causal_conv1d(x, weight, bias=None, activation=None, **kwargs):
        output = torch.nn.functional.conv1d(
            x, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.shape[1])[..., :x.shape[-1]]
        if activation in ('silu', 'swish'):
            output = torch.nn.functional.silu(output)
        elif activation is not None:
            raise ValueError(f'Unsupported activation: {activation}')
        return output

    # Some Transformers versions resolve kernels as module globals.
    monkeypatch.setattr(qwen, 'causal_conv1d_fn', cpu_causal_conv1d, raising=False)
    torch_delta_rule = inspect.unwrap(qwen.torch_chunk_gated_delta_rule)
    monkeypatch.setattr(qwen, 'torch_chunk_gated_delta_rule', torch_delta_rule)
    monkeypatch.setattr(qwen, 'chunk_gated_delta_rule', torch_delta_rule, raising=False)
    model = qwen.Qwen3_5ForCausalLM(config).train()
    mixer = model.model.layers[0].linear_attn
    monkeypatch.setattr(mixer, 'causal_conv1d_fn', None, raising=False)
    monkeypatch.setattr(mixer, 'chunk_gated_delta_rule', torch_delta_rule, raising=False)
    GatedDeltaNetPaddingFreePatch()(model)
    assert supports_shared_gdn(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    prefix = torch.arange(64) % 16
    tokens = torch.stack([torch.cat((prefix, torch.tensor(tail))) for tail in ([17, 18, 19], [20, 21, 0])])
    valid = torch.ones_like(tokens, dtype=torch.bool)
    valid[1, -1] = False
    positions = torch.arange(tokens.shape[1]).expand(4, 2, -1).clone()
    positions[:, 1, -1] = -1
    inputs = {'input_ids': tokens, 'attention_mask': valid, 'position_ids': positions}
    packed = pack_shared_prefix(inputs, config, shared_gdn=True)
    assert packed is not None and packed.inputs['twinkle_shared_prefix_layout'] == (64, 2)
    reference = model(**inputs, use_cache=False).logits
    packed_logits = model(**packed.inputs).logits
    shared = packed.restore_logits(packed_logits)
    torch.testing.assert_close(reference[valid], shared[valid], rtol=2e-4, atol=2e-5)
    suffix_mask = valid.clone()
    suffix_mask[:, :64] = False
    labels = torch.roll(tokens, -1, dims=1).masked_fill(~suffix_mask, 0)
    reference_logps = reference.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    supervised_labels = labels.masked_fill(~suffix_mask, -100)
    plan = plan_supervised_logits(supervised_labels, packed)
    projected_logits = model(**packed.inputs, logits_to_keep=plan.positions).logits
    shared_logps = plan.logps(projected_logits, supervised_labels)
    torch.testing.assert_close(shared_logps[suffix_mask], reference_logps[suffix_mask], rtol=2e-4, atol=2e-5)
    params = tuple(model.parameters())
    for expected, actual in zip(
        torch.autograd.grad(-reference_logps[suffix_mask].mean(), params),
        torch.autograd.grad(-shared_logps[suffix_mask].mean(), params),
    ):
        torch.testing.assert_close(expected, actual, rtol=5e-4, atol=2e-5)

    perturbed = tokens.clone()
    perturbed[0, 64:] = torch.tensor([23, 24, 25])
    repacked = pack_shared_prefix(dict(inputs, input_ids=perturbed), config, shared_gdn=True)
    with torch.no_grad():
        perturbed_logits = repacked.restore_logits(model(**repacked.inputs).logits)
    torch.testing.assert_close(perturbed_logits[1], shared[1])


def test_forward_backward_keeps_prefix_option_out_of_loss_and_backward():
    from twinkle.model.transformers.transformers import TransformersModel

    calls = []

    class ModelStub:
        strategy = SimpleNamespace(owns_update_step=lambda: True)
        def forward(self, **kwargs):
            calls.append(('forward', kwargs))
            return {}

        def calculate_loss(self, **kwargs):
            calls.append(('loss', kwargs))
            optimizer.train_status.loss_value = 0.5
            return 0.5

        def backward(self, **kwargs):
            calls.append(('backward', kwargs))

    for option in ({}, {'share_prefix': False}, {'share_prefix': True}):
        calls.clear()
        optimizer = SimpleNamespace(train_status=SimpleNamespace(num_tokens=0))
        outputs = TransformersModel._forward_backward_micro_batch(
            ModelStub(), inputs=['sample'], optimizer_config=optimizer, loss_key=None, loss_weight=1.0,
            global_normalizer=None, loss_scale=1.0, sync_gradients=True, increment_step=True, sentinel=1, **option)
        assert outputs == {'loss': 0.5}
        assert ('share_prefix' in calls[0][1]) is (option.get('share_prefix') is True)
        assert calls[1:] == [
            ('loss', {'loss_key': None, 'loss_weight': 1.0, 'global_normalizer': None, 'defer_scalar': False, 'sentinel': 1}),
            ('backward', {'increment_step': True, 'sync_gradients': True, 'sentinel': 1}),
        ]


@pytest.mark.parametrize('loss_name', ['CrossEntropyLoss', 'GRPOLoss', 'ChunkedLinearCrossEntropyLoss'])
def test_prefix_sharing_through_training_entry_point(tmp_path, monkeypatch, loss_name):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from transformers import PreTrainedTokenizerFast
    from twinkle import Platform, initialize
    from twinkle.model.transformers.transformers import TransformersModel

    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')
    monkeypatch.setattr(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
    initialize(mode='local')
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    vocab = {'[PAD]': 0, '[UNK]': 1} | {f't{i}': i for i in range(2, 32)}
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordPiece(vocab, unk_token='[UNK]')),
                            pad_token='[PAD]', unk_token='[UNK]').save_pretrained(tmp_path)

    def run(share, loss_kwargs, *, full_scores=False):
        model = TransformersModel(model_id=str(tmp_path), attn_implementation='sdpa',
                                  mixed_precision='no', gradient_checkpointing=False)
        model.set_processor('InputProcessor', padding_free=False, padding_side='right')
        model.set_optimizer('AdamW', lr=1e-3)
        loss_options = {'chunk_size': 2} if loss_name == 'ChunkedLinearCrossEntropyLoss' else {}
        model.set_loss(loss_name, **loss_options)
        inputs = [
            {'input_ids': [2, 3, 4, 5, 6, 7, 8, 9], 'labels': [-100] * 5 + [8, 9, -100]},
            {'input_ids': [2, 3, 4, 5, 6, 7, 10, 11], 'labels': [-100] * 5 + [10, 11, -100]},
        ]
        shapes = []
        projections = []

        def record_inputs(module, args, kwargs):
            shapes.append(tuple(kwargs['input_ids'].shape))
            if 'logits_to_keep' in kwargs:
                projections.append(kwargs['logits_to_keep'].tolist())

        handle = model.model.register_forward_pre_hook(record_inputs, with_kwargs=True)
        if full_scores:
            loss_kwargs = dict(loss_kwargs, output_fields=('logps',))
        try:
            result = model.forward_backward(inputs=inputs, micro_batch_size=2, share_prefix=share, **loss_kwargs)
        finally:
            handle.remove()
        gradients = {name: param.grad.detach().clone()
                     for name, param in model.model.named_parameters() if param.grad is not None}
        assert gradients and any(gradient.abs().max() > 0 for gradient in gradients.values())
        projected = share and not full_scores and loss_name != 'ChunkedLinearCrossEntropyLoss'
        assert projections == ([[5, 6, 8]] if projected else [])
        return result, gradients, shapes

    loss_kwargs = {}
    if loss_name == 'GRPOLoss':
        loss_kwargs = {'old_logps': [[-3.5, -3.5], [-3.5, -3.5]], 'advantages': [1.0, -1.0]}
    baseline, baseline_grads, baseline_shapes = run(False, loss_kwargs)
    shared, shared_grads, shared_shapes = run(True, loss_kwargs)
    assert baseline_shapes == [(2, 8)]
    if loss_name == 'ChunkedLinearCrossEntropyLoss':
        assert shared_shapes == baseline_shapes
        assert shared.get('logps') is None
    else:
        assert shared_shapes == [(1, 10)]
        torch.testing.assert_close(shared['logps'][:, 5:7], baseline['logps'][:, 5:7], atol=1e-5, rtol=1e-5)
    assert shared['loss'] == pytest.approx(baseline['loss'], rel=1e-5, abs=1e-6)
    torch.testing.assert_close(shared_grads, baseline_grads, atol=1e-6, rtol=1e-4)
    if loss_name == 'CrossEntropyLoss':
        full, full_grads, full_shapes = run(True, loss_kwargs, full_scores=True)
        assert full_shapes == shared_shapes
        torch.testing.assert_close(full['logps'], baseline['logps'], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(full_grads, baseline_grads, atol=1e-6, rtol=1e-4)


def test_varlen_layout_restores_rows_and_convolution_history():
    from twinkle.model.transformers.prefix_varlen import pack_varlen

    ids = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 5, 6, 7], [8, 9, 10, 0, 0], [8, 9, 10, 0, 0]])
    valid = ids.ne(0)
    packed = pack_varlen({}, ids, torch.arange(5).expand_as(ids), valid)
    layout = packed.inputs['twinkle_shared_prefix_layout']
    assert layout.trunks == [2, 3]
    assert layout.branches == [2, 3]
    assert layout.q_ends == (2, 5, 7, 10)
    assert layout.k_ends == (2, 5, 9, 14)
    x = packed.inputs['input_ids'].flatten()
    assert x[layout.kv].tolist() == [1, 2, 8, 9, 10, 1, 2, 3, 4, 1, 2, 5, 6, 7]
    torch.testing.assert_close(x[packed.restore_indices][valid], ids[valid])
    source, body = layout.conv_indices(3)
    stream = torch.nn.functional.pad(x, (0, 1))[source]
    windows = stream.unfold(0, 4, 1)[body - 3]
    expected = torch.nn.functional.pad(ids, (3, 0)).unfold(1, 4, 1)
    torch.testing.assert_close(windows[packed.restore_indices][valid], expected[valid])
    with pytest.raises(RuntimeError, match='full_attention'):
        layout.verify(SimpleNamespace(num_hidden_layers=1))


def test_prefix_planner_keeps_pairs_and_splits_for_dp():
    from twinkle.model.micro_batch import MicroBatchConfig, plan_prefix_batches

    rows = [{'input_ids': [token] * 8 + [i]} for i, token in enumerate([1, 1, 2, 2, 2])]
    fixed = MicroBatchConfig(micro_batch_size=3)
    assert plan_prefix_batches(rows, fixed, padding_free=False) == [[0, 1], [2, 3, 4]]
    dynamic = MicroBatchConfig(micro_batch_size=4, dynamic_batching=True, max_tokens_per_micro_batch=27)
    plan = plan_prefix_batches(rows, dynamic, padding_free=False, min_micro_batches=3)
    assert len(plan) == 3 and max(map(len, plan)) <= 3
    assert sum(plan, []) == list(range(5))


def test_varlen_long_prompt_has_no_quadratic_layout():
    from twinkle.model.transformers.prefix_varlen import pack_varlen

    ids = torch.ones(2, 16384, dtype=torch.long)
    ids[1, -1] = 2
    packed = pack_varlen({}, ids, torch.arange(ids.size(1)).expand_as(ids), ids.bool())
    assert packed.inputs['attention_mask'] is None
    assert packed.inputs['input_ids'].shape == (1, 16385)
    assert packed.inputs['twinkle_shared_prefix_layout'].kv.numel() == 16383 + 2 * 16384


@pytest.mark.parametrize('size', [7, 8, 9])
def test_prefix_dp_boundaries_align_all_columns(size):
    from twinkle.infra.dispatch import _dispatch_args
    from twinkle.utils.device_mesh import DeviceMesh

    mesh = SimpleNamespace(world_size=2, data_world_size=2, get_data_rank_from_global_rank=lambda rank: rank)
    mesh.get_slice = lambda count, rank: DeviceMesh.get_slice(mesh, count, rank)
    # A group boundary at 3 must not move the rank cut, even when all rows fit.
    rows = [{'input_ids': [1 if i < 3 else 2, i]} for i in range(size)]
    kwargs = dict(inputs=rows, share_prefix=True, micro_batch_size=8,
                  advantages=list(range(size)), old_logps=torch.arange(size)[:, None])
    parts = _dispatch_args([0, 1], 'slice_dp', 'all', mesh, (), kwargs)
    assert [len(part['inputs']) for _, _, part in parts] == [(size + 1) // 2, size // 2]
    assert [row for _, _, part in parts for row in part['inputs']] == rows
    for _, _, part in parts:
        ids = [row['input_ids'][-1] for row in part['inputs']]
        assert ids == part['advantages'] == part['old_logps'].flatten().tolist()
