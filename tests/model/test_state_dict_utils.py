# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import torch.nn as nn

from twinkle.model.state_dict_utils import (
    collect_local_state,
    is_lora_state_key,
    is_saveable_adapter_key,
    key_belongs_to_adapter,
    normalize_adapter_keys,
    remap_optimizer_state_names,
    transform_optimizer_state_tensors,
    with_tied_weight_aliases,
)


class TestAdapterKeyPredicates:

    def test_lora_state_key_matches_all_three_markers(self):
        assert is_lora_state_key('model.layers.0.lora_A.weight')
        assert is_lora_state_key('model.layers.0.lora_B.weight')
        assert is_lora_state_key('model.lora_embedding_A')

    def test_lora_state_key_is_substring_semantics(self):
        # Marker matching is substring-based (legacy swift semantics): a name merely
        # containing the marker counts, even without dot boundaries.
        assert is_lora_state_key('xxlora_Ayy')

    def test_lora_state_key_rejects_plain_parameter(self):
        assert not is_lora_state_key('model.layers.0.mlp.q_proj.weight')
        assert not is_lora_state_key('')

    def test_saveable_adapter_key_includes_modules_to_save_segment(self):
        assert is_saveable_adapter_key('model.layers.0.mlp.modules_to_save.default.q_proj.weight')

    def test_saveable_adapter_key_requires_dotted_segment(self):
        # MODULES_TO_SAVE_SEGMENT is '.modules_to_save.'; a token merely containing
        # the words without both dot boundaries must not be treated as saveable.
        assert not is_saveable_adapter_key('modules_to_save.weight')
        assert not is_saveable_adapter_key('model.my_modules_to_save.weight')

    def test_saveable_adapter_key_rejects_plain_parameter(self):
        assert not is_saveable_adapter_key('model.layers.0.mlp.q_proj.weight')


class TestKeyBelongsToAdapter:
    """Adapter-ownership predicate: lora infix, modules_to_save infix, trainable_tokens suffix."""

    def test_lora_infix_shape(self):
        assert key_belongs_to_adapter('model.layers.0.q_proj.lora_A.default.weight', 'default')
        assert key_belongs_to_adapter('model.lora_embedding_A.decision', 'decision')

    def test_modules_to_save_infix_shape(self):
        assert key_belongs_to_adapter('model.head.modules_to_save.default.weight', 'default')
        assert key_belongs_to_adapter('model.head.modules_to_save.decision.temperature', 'decision')

    def test_trainable_tokens_suffix_shape(self):
        # ParameterDict key: the adapter name is the LAST component, no trailing dot.
        assert key_belongs_to_adapter('model.embed_tokens.trainable_tokens_delta.default', 'default')
        assert key_belongs_to_adapter('model.embed_tokens.trainable_tokens_delta.decision', 'decision')

    def test_other_adapter_is_excluded_in_every_shape(self):
        assert not key_belongs_to_adapter('model.q_proj.lora_A.other.weight', 'default')
        assert not key_belongs_to_adapter('model.head.modules_to_save.other.weight', 'default')
        assert not key_belongs_to_adapter('model.embed_tokens.trainable_tokens_delta.other', 'default')

    def test_non_saveable_key_is_excluded_even_with_matching_segment(self):
        assert not key_belongs_to_adapter('model.layers.0.mlp.q_proj.weight', 'default')
        assert not key_belongs_to_adapter('model.decoder.default', 'default')

    def test_lora_and_modules_to_save_behaviour_matches_legacy_infix_test(self):
        # The predicate must agree with `is_saveable_adapter_key and '.<adapter>.' in name`.
        names = [
            'model.q_proj.lora_A.default.weight',
            'model.q_proj.lora_B.other.weight',
            'model.head.modules_to_save.default.weight',
            'model.head.modules_to_save.other.weight',
            'model.layers.0.mlp.q_proj.weight',
            'x.default.a.default.b',
            'xxlora_Ayy.default.weight',
        ]
        for name in names:
            legacy = is_saveable_adapter_key(name) and '.default.' in name
            assert key_belongs_to_adapter(name, 'default') == legacy, name


class TestCollectLocalState:

    class _Nested(nn.Module):

        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 2, bias=False)
            self.register_buffer('persist', torch.ones(3))
            self.register_buffer('vanish', torch.zeros(3), persistent=False)
            self.child = nn.Identity()
            self.child.register_buffer('persist', torch.full((2, ), 2.0))

    def test_parameters_only_by_default(self):
        owner = self._Nested()
        state = collect_local_state(owner)
        assert set(state) == {'linear.weight'}
        assert state['linear.weight'] is owner.linear.weight

    def test_include_buffers_adds_persistent_only(self):
        owner = self._Nested()
        state = collect_local_state(owner, include_buffers=True)
        assert set(state) == {'linear.weight', 'persist', 'child.persist'}
        assert state['persist'] is owner._buffers['persist']
        assert state['child.persist'] is owner.child._buffers['persist']

    def test_non_persistent_buffer_is_never_collected(self):
        owner = self._Nested()
        for include_buffers in (False, True):
            assert 'vanish' not in collect_local_state(owner, include_buffers=include_buffers)


class TestNormalizeAdapterKeys:

    def test_modules_to_save_segment_collapses(self):
        state = {'model.layers.0.mlp.modules_to_save.default.q_proj.weight': 1}
        assert normalize_adapter_keys(state, 'default') == {'model.layers.0.mlp.q_proj.weight': 1}

    def test_plain_adapter_segment_collapses(self):
        state = {'model.layers.0.mlp.q_proj.lora_A.default.weight': 1}
        assert normalize_adapter_keys(state, 'default') == {'model.layers.0.mlp.q_proj.lora_A.weight': 1}

    def test_keys_without_wrapper_segments_are_untouched(self):
        state = {'model.layers.0.mlp.q_proj.weight': 1}
        assert normalize_adapter_keys(state, 'default') == state

    def test_only_the_named_adapter_segment_is_stripped(self):
        # A modules_to_save segment written under a different adapter name is left
        # alone: the strip is scoped to the requested adapter.
        state = {'a.modules_to_save.other.b': 1}
        assert normalize_adapter_keys(state, 'default') == {'a.modules_to_save.other.b': 1}

    def test_replace_hits_every_occurrence(self):
        state = {'x.default.a.default.b': 1}
        assert normalize_adapter_keys(state, 'default') == {'x.a.b': 1}


class TestRemapOptimizerStateNames:

    def test_empty_mapping_returns_early_without_touching_state(self):
        state_dict = {'state': {'old.x': 1}, 'param_groups': [{'params': [0], 'param_names': ['old.x']}]}
        before = {k: dict(v) if isinstance(v, dict) else list(v) for k, v in state_dict.items()}
        remap_optimizer_state_names(state_dict, {})
        assert state_dict == before

    def test_string_state_keys_remap_and_numeric_ids_survive(self):
        state_dict = {'state': {'old.x': 'v1', 7: 'v2'}}
        remap_optimizer_state_names(state_dict, {'old.x': 'new.x'})
        assert state_dict['state'] == {'new.x': 'v1', 7: 'v2'}

    def test_param_groups_remap_names_but_keep_numeric_params(self):
        state_dict = {'param_groups': [{'params': [0, 1], 'param_names': ['old.a', 'keep.b']}]}
        remap_optimizer_state_names(state_dict, {'old.a': 'new.a'})
        assert state_dict['param_groups'][0]['params'] == [0, 1]
        assert state_dict['param_groups'][0]['param_names'] == ['new.a', 'keep.b']

    def test_missing_state_key_is_tolerated(self):
        state_dict = {'param_groups': [{'params': [0]}]}
        remap_optimizer_state_names(state_dict, {'old.a': 'new.a'})
        assert state_dict == {'param_groups': [{'params': [0]}]}


class TestWithTiedWeightAliases:

    class _Tied(nn.Module):

        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 3)
            self.head = nn.Linear(3, 4, bias=False)
            self.head.weight = self.embed_tokens.weight

    def test_tied_alias_is_expanded_from_the_present_source(self):
        model = self._Tied()
        state_dict = {'embed_tokens.weight': model.embed_tokens.weight}
        expanded = with_tied_weight_aliases(model, state_dict)
        assert set(expanded) == {'embed_tokens.weight', 'head.weight'}
        assert expanded['head.weight'] is model.embed_tokens.weight

    def test_untied_parameter_gains_no_alias(self):
        model = self._Tied()
        model.other = nn.Linear(3, 3, bias=False)
        state_dict = {'embed_tokens.weight': model.embed_tokens.weight}
        expanded = with_tied_weight_aliases(model, state_dict)
        assert 'other.weight' not in expanded

    def test_alias_group_without_a_present_source_is_skipped(self):
        model = self._Tied()
        state_dict = {'other.weight': torch.zeros(1)}
        expanded = with_tied_weight_aliases(model, state_dict)
        assert 'head.weight' not in expanded

    def test_existing_entries_are_not_overwritten(self):
        model = self._Tied()
        replacement = torch.zeros(3, 4)
        state_dict = {'embed_tokens.weight': replacement, 'head.weight': replacement}
        expanded = with_tied_weight_aliases(model, state_dict)
        assert expanded['head.weight'] is replacement
        assert expanded['embed_tokens.weight'] is replacement

    def test_triple_tie_expands_every_name(self):
        model = nn.Module()
        shared = nn.Parameter(torch.randn(2, 2))
        first = nn.Linear(2, 2, bias=False)
        second = nn.Linear(2, 2, bias=False)
        third = nn.Linear(2, 2, bias=False)
        for module, name in ((first, 'first'), (second, 'second'), (third, 'third')):
            module.weight = shared
            setattr(model, name, module)
        state_dict = {'second.weight': shared}
        expanded = with_tied_weight_aliases(model, state_dict)
        assert set(expanded) == {'first.weight', 'second.weight', 'third.weight'}
        assert expanded['first.weight'] is shared
        assert expanded['third.weight'] is shared


class TestTransformOptimizerStateTensors:
    """Copy-on-write contract: ``Optimizer.state_dict()`` aliases the live per-parameter state
    dicts, so rank transforms must never mutate them in place."""

    max_r, r, k, out = 32, 8, 16, 16
    names = {
        0: 'base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight',
        1: 'base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight',
    }

    def _optimizer(self):
        from torch.optim import AdamW
        pA = nn.Parameter(torch.randn(self.max_r, self.k))
        pB = nn.Parameter(torch.randn(self.out, self.max_r))
        opt = AdamW([pA, pB], lr=1e-4, foreach=True)
        pA.grad = torch.randn_like(pA)
        pB.grad = torch.randn_like(pB)
        opt.step()
        return opt, pA, pB

    def _state_dict(self, opt):
        sd = opt.state_dict()
        for group in sd['param_groups']:
            group['param_names'] = [self.names[i] for i in group['params']]
        return sd

    def _save_transform(self, name, tensor):
        from twinkle.model.multi_lora import MultiLora
        dim = MultiLora._rank_dim(name, tensor.ndim)
        if dim is None:
            return tensor
        return MultiLora._slice_rank_tensor(name, tensor, self.r).clone()

    def _load_transform(self, name, tensor):
        from twinkle.model.multi_lora import MultiLora
        dim = MultiLora._rank_dim(name, tensor.ndim)
        if dim is None:
            return tensor
        shape = list(tensor.shape)
        shape[dim] = self.max_r
        return MultiLora._copy_rank_tensor(name, tensor.new_zeros(shape), tensor)

    def test_save_transform_does_not_mutate_live_optimizer_state(self):
        opt, pA, pB = self._optimizer()
        live_A = opt.state[pA]['exp_avg']
        live_B = opt.state[pB]['exp_avg']
        live_A_clone = live_A.clone()
        live_B_clone = live_B.clone()
        sd = self._state_dict(opt)
        # The inner entry really is the live dict.
        assert sd['state'][0] is opt.state[pA]
        transform_optimizer_state_tensors(sd, self._save_transform)
        # Live moments keep their object identity, slot shape and values.
        assert opt.state[pA]['exp_avg'] is live_A
        assert opt.state[pB]['exp_avg'] is live_B
        assert tuple(live_A.shape) == (self.max_r, self.k)
        assert tuple(live_B.shape) == (self.out, self.max_r)
        assert torch.equal(live_A, live_A_clone)
        assert torch.equal(live_B, live_B_clone)

    def test_save_transform_slices_the_checkpoint_entry(self):
        opt, pA, _ = self._optimizer()
        sd = self._state_dict(opt)
        transform_optimizer_state_tensors(sd, self._save_transform)
        assert tuple(sd['state'][0]['exp_avg'].shape) == (self.r, self.k)
        assert tuple(sd['state'][1]['exp_avg'].shape) == (self.out, self.r)
        assert tuple(sd['state'][0]['exp_avg_sq'].shape) == (self.r, self.k)
        # The checkpoint slice carries the first r rows of the live moment, not zeros.
        assert torch.equal(sd['state'][0]['exp_avg'], opt.state[pA]['exp_avg'][:self.r])

    def test_training_continues_after_save_transform(self):
        opt, pA, pB = self._optimizer()
        sd = self._state_dict(opt)
        transform_optimizer_state_tensors(sd, self._save_transform)
        opt.zero_grad(set_to_none=True)
        pA.grad = torch.randn_like(pA)
        pB.grad = torch.randn_like(pB)
        opt.step()
        assert tuple(opt.state[pA]['exp_avg'].shape) == (self.max_r, self.k)

    def test_identity_transform_keeps_entry_object(self):
        opt, pA, _ = self._optimizer()
        sd = self._state_dict(opt)
        entry = sd['state'][0]
        transform_optimizer_state_tensors(sd, lambda name, tensor: tensor)
        # No copy when nothing changed: DCP/DTensor paths keep object identity.
        assert sd['state'][0] is entry
        assert sd['state'][0] is opt.state[pA]

    def test_load_zero_pad_does_not_mutate_source_checkpoint(self):
        opt, pA, _ = self._optimizer()
        sd = self._state_dict(opt)
        transform_optimizer_state_tensors(sd, self._save_transform)
        saved_A = sd['state'][0]['exp_avg']
        saved_A_clone = saved_A.clone()
        # Load side: zero-pad the rank-r checkpoint moment back into the max_r slot.
        transform_optimizer_state_tensors(sd, self._load_transform)
        assert tuple(sd['state'][0]['exp_avg'].shape) == (self.max_r, self.k)
        assert torch.equal(sd['state'][0]['exp_avg'][:self.r], saved_A_clone)
        assert torch.count_nonzero(sd['state'][0]['exp_avg'][self.r:]) == 0
        # The rank-r source tensor handed to the load transform is left intact.
        assert torch.equal(saved_A, saved_A_clone)
        assert tuple(saved_A.shape) == (self.r, self.k)

    def test_scalar_step_is_left_alone(self):
        opt, pA, _ = self._optimizer()
        sd = self._state_dict(opt)
        step_before = sd['state'][0]['step']
        transform_optimizer_state_tensors(sd, self._save_transform)
        assert sd['state'][0]['step'] is step_before


class _FakePeftModel(torch.nn.Module):

    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def merge_adapter(self):
        self.calls.append('merge')

    def unmerge_adapter(self):
        self.calls.append('unmerge')


def test_merged_lora_adapters_unmerges_on_error(monkeypatch):
    from twinkle.model import state_dict_utils

    monkeypatch.setattr(state_dict_utils, 'PeftModel', _FakePeftModel)
    calls = []
    model = _FakePeftModel(calls)
    with pytest.raises(RuntimeError, match='boom'):
        with state_dict_utils.merged_lora_adapters([model]):
            assert calls == ['merge']
            raise RuntimeError('boom')
    assert calls == ['merge', 'unmerge']


def test_lora_state_key_matches_dora_magnitude_scope():
    from twinkle.checkpoint_engine.weight_keys import is_lora_key
    from twinkle.model.state_dict_utils import is_lora_state_key

    for name in (
            'layer.lora_A.weight',
            'layer.lora_B.weight',
            'layer.lora_embedding.weight',
            'layer.lora_magnitude_vector',
            'layer.base_layer.weight',
    ):
        assert is_lora_state_key(name) == is_lora_key(name)
