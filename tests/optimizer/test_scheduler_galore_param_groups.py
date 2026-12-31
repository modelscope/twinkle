# Copyright (c) ModelScope Contributors. All rights reserved.

import math

import pytest
import torch
from torch import nn

from twinkle.module.optimizer.galore.galore_projector import GaLoreProjector
from twinkle.module.optimizer.galore.galore_adamw import GaLoreAdamW
from twinkle.module.scheduler import CosineWarmupScheduler, LinearWarmupScheduler
from twinkle.module.optimizer.param_groups import apply_param_groups_spec, validate_param_groups_spec


def _opt():
    return torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)


class TestCosineWarmupScheduler:
    """Warmup ramp, peak, midpoint phase, num_cycles, end value."""

    def test_warmup_linear_from_zero(self):
        s = CosineWarmupScheduler(_opt(), num_warmup_steps=10, num_training_steps=100)
        assert s._lr_lambda(0) == 0.0
        assert s._lr_lambda(5) == 0.5
        assert s._lr_lambda(9) == 0.9

    def test_warmup_end_is_one(self):
        s = CosineWarmupScheduler(_opt(), num_warmup_steps=10, num_training_steps=100)
        assert s._lr_lambda(10) == pytest.approx(1.0)

    def test_midpoint_hand_computed(self):
        s = CosineWarmupScheduler(_opt(), num_warmup_steps=10, num_training_steps=110)
        # progress = (60-10)/100 = 0.5 -> 0.5 * (1 + cos(pi/2)) = 0.5
        assert s._lr_lambda(60) == pytest.approx(0.5)

    def test_num_cycles_one_crosses_zero(self):
        s = CosineWarmupScheduler(_opt(), num_warmup_steps=0, num_training_steps=100, num_cycles=1.0)
        # progress 0.5 with cycles=1: cos(pi) = -1 -> 0
        assert s._lr_lambda(50) == pytest.approx(0.0)

    def test_end_value_zero(self):
        s = CosineWarmupScheduler(_opt(), num_warmup_steps=10, num_training_steps=100)
        assert s._lr_lambda(100) == pytest.approx(0.0)

    def test_zero_warmup_no_division_error(self):
        s = CosineWarmupScheduler(_opt(), num_warmup_steps=0, num_training_steps=10)
        assert s._lr_lambda(0) == pytest.approx(1.0)  # straight into the cosine


class TestLinearWarmupScheduler:
    """Decay slope, past-the-end clamp, zero warmup, optimizer integration."""

    def test_tail_linear_decay_hand_computed(self):
        s = LinearWarmupScheduler(_opt(), num_warmup_steps=10, num_training_steps=110)
        # progress = 50/100 = 0.5 -> factor 0.5
        assert s._lr_lambda(60) == pytest.approx(0.5)

    def test_past_total_clamps_to_zero(self):
        s = LinearWarmupScheduler(_opt(), num_warmup_steps=10, num_training_steps=100)
        assert s._lr_lambda(120) == 0.0

    def test_zero_warmup_no_division_error(self):
        s = LinearWarmupScheduler(_opt(), num_warmup_steps=0, num_training_steps=10)
        assert s._lr_lambda(0) == pytest.approx(1.0)

    def test_get_lr_integration(self):
        # The lambda is wired into the optimizer's scheduler, not just callable.
        param = nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([param], lr=1.0)
        s = LinearWarmupScheduler(opt, num_warmup_steps=2, num_training_steps=4)
        # LambdaLR steps once at construction (epoch 0): lambda(0) = 0/2 = 0.
        assert s.get_last_lr()[0] == pytest.approx(0.0)
        s.step()
        assert s.get_last_lr()[0] == pytest.approx(0.5)  # epoch 1: 1/2
        s.step()
        assert s.get_last_lr()[0] == pytest.approx(1.0)  # epoch 2: warmup complete


class TestGaLoreProjector:
    """Shapes, reconstruction error, subspace refresh."""

    def test_project_shapes_tall_matrix(self):
        p = GaLoreProjector(rank=2)
        grad = torch.randn(8, 4)
        low = p.project(grad, iter=0)
        assert low.shape == (8, 2)

    def test_project_shapes_wide_matrix(self):
        p = GaLoreProjector(rank=2)
        grad = torch.randn(4, 8)
        low = p.project(grad, iter=0)
        assert low.shape == (2, 8)

    def test_project_back_reconstructs_low_error(self):
        p = GaLoreProjector(rank=4, scale=1.0)
        torch.manual_seed(3)
        grad = torch.randn(16, 8)
        low = p.project(grad, iter=0)
        back = p.project_back(low)
        # A rank-4 reconstruction of a random 16x8 gradient is a heavy projection but must
        # stay in the same magnitude class (not collapse to zero, not explode).
        assert back.shape == grad.shape
        assert 0.05 < (back.norm() / grad.norm()).item() < 1.0

    def test_project_back_identity_when_rank_full(self):
        # rank == the smaller dimension: the subspace spans the whole gradient.
        p = GaLoreProjector(rank=8)
        torch.manual_seed(3)
        grad = torch.randn(16, 8)
        low = p.project(grad, iter=0)
        back = p.project_back(low)
        torch.testing.assert_close(back, grad, atol=1e-5, rtol=1e-4)

    def test_update_proj_gap_refreshes_subspace(self):
        p = GaLoreProjector(rank=2, update_proj_gap=3)
        torch.manual_seed(3)
        grad = torch.randn(8, 4)
        p.project(grad, iter=0)
        first = p.ortho_matrix.clone()
        p.project(grad, iter=1)  # 1 % 3 != 0: kept
        assert torch.equal(p.ortho_matrix, first)
        torch.manual_seed(4)
        grad2 = torch.randn(8, 4)
        p.project(grad2, iter=3)  # 3 % 3 == 0: refreshed
        assert not torch.equal(p.ortho_matrix, first)


class TestGaLoreAdamW:
    """Group isolation, single-step movement, config validation."""

    def _model(self):
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))

    def test_galore_group_moves_and_plain_group_untouched(self):
        # A GaLore group carries only 2D weights (the projection needs a matrix); the plain
        # group holds the same-named reference weights so the delta proves the step ran.
        model = self._model()
        before = list(model[0].parameters())[0].detach().clone()
        before_other = list(model[1].parameters())[0].detach().clone()
        opt = GaLoreAdamW([dict(params=[model[0].weight], lr=1e-2, weight_decay=0.0,
                                rank=2, update_proj_gap=10, scale=1.0, proj_type='std')],
                          lr=1e-2, weight_decay=0.0)
        loss = (model[0](torch.ones(1, 4)) ** 2).sum()
        loss.backward()
        opt.step()
        moved = (list(model[0].parameters())[0] - before).norm()
        assert torch.isfinite(moved) and moved > 0
        # A parameter outside the GaLore group is unaffected by its state.
        assert torch.allclose(list(model[1].parameters())[0], before_other)

    def test_single_galore_step_finite(self):
        model = self._model()
        opt = GaLoreAdamW([dict(params=[model[0].weight], rank=2, update_proj_gap=10,
                                scale=1.0, proj_type='std')], lr=1e-3)
        loss = (model[0](torch.ones(1, 4)) ** 2).sum()
        loss.backward()
        opt.step()
        assert torch.isfinite(list(model[0].parameters())[0]).all()


class TestValidateParamGroupsSpec:
    """Every malformed shape is rejected loudly."""

    def test_non_list_rejected(self):
        with pytest.raises(TypeError, match='list of rule dicts'):
            validate_param_groups_spec({'match': {'name': 'x'}, 'lr_mult': 2})

    @pytest.mark.parametrize('rule,match_text', [
        ('not-a-dict', 'must be a dict'),
        ({'lr_mult': 2}, 'non-empty "match"'),
        ({'match': {}, 'lr_mult': 2}, 'non-empty "match"'),
        ({'match': {'name': 'x'}, 'nope': 1}, 'unknown key'),
        ({'match': {'name': 'x', 'bogus': 1}, 'lr_mult': 2}, 'unknown key'),
        ({'match': {'name': 'x'}, 'lr': 1, 'lr_mult': 2}, 'exclusive'),
        ({'match': {'name': 'x'}}, 'neither lr nor weight_decay'),
    ])
    def test_malformed_rules_rejected(self, rule, match_text):
        with pytest.raises(ValueError, match=match_text):
            validate_param_groups_spec([rule])


def _groups(model):
    decay, no_decay, names_d, names_n = [], [], [], []
    for name, p in model.named_parameters():
        if 'bias' in name or p.ndim <= 1:
            no_decay.append(p)
            names_n.append(name)
        else:
            decay.append(p)
            names_d.append(name)
    return [
        {'params': decay, 'param_names': names_d, 'weight_decay': 0.1, 'lr': 1e-3},
        {'params': no_decay, 'param_names': names_n, 'weight_decay': 0.0, 'lr': 1e-3},
    ]


class TestApplyParamGroupsSpec:
    """First-match-wins splitting, lr forms, decay inheritance."""

    def _model(self):
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))

    def test_name_glob_splits_and_multiplies_lr(self):
        model = self._model()
        spec = [{'match': {'name': '0.weight'}, 'lr_mult': 2.0}]
        out = apply_param_groups_spec(_groups(model), spec, model=model,
                                      tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})
        by_names = {tuple(g['param_names']): g for g in out}
        (names, g) = next((k, v) for k, v in by_names.items() if '0.weight' in k)
        assert g['lr'] == pytest.approx(2e-3)
        # weight_decay inherited from the source group.
        assert g['weight_decay'] == pytest.approx(0.1)

    def test_absolute_lr_and_decay_override(self):
        model = self._model()
        spec = [{'match': {'name': '*.bias'}, 'lr': 5e-4, 'weight_decay': 0.2}]
        out = apply_param_groups_spec(_groups(model), spec, model=model,
                                      tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})
        (names, g) = next((tuple(g['param_names']), g) for g in out if 'bias' in (g['param_names'][0] if g['param_names'] else ''))
        assert g['lr'] == pytest.approx(5e-4)
        assert g['weight_decay'] == pytest.approx(0.2)

    def test_base_bucket_untouched(self):
        model = self._model()
        spec = [{'match': {'name': 'nonexistent.*'}, 'lr_mult': 100.0}]
        out = apply_param_groups_spec(_groups(model), spec, model=model,
                                      tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})
        # Base buckets are per source group (decay / no-decay), so count across both.
        base_params = [p for g in out if g['lr'] == pytest.approx(1e-3) for p in g['params']]
        assert len(base_params) == 4  # everything unmatched

    def test_ndim_match(self):
        model = self._model()
        spec = [{'match': {'ndim': 1}, 'lr_mult': 3.0}]
        out = apply_param_groups_spec(_groups(model), spec, model=model,
                                      tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})
        rule_groups = [g for g in out if g['lr'] == pytest.approx(3e-3)]
        assert all(p.ndim == 1 for g in rule_groups for p in g['params'])

    def test_module_type_match(self):
        model = self._model()
        spec = [{'match': {'module_type': 'Linear'}, 'lr_mult': 4.0}]
        out = apply_param_groups_spec(_groups(model), spec, model=model,
                                      tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})
        rule_groups = [g for g in out if g['lr'] == pytest.approx(4e-3)]
        matched_names = [n for g in rule_groups for n in g['param_names']]
        assert '0.weight' in matched_names

    def test_unknown_tower_role_rejected(self):
        model = self._model()
        spec = [{'match': {'tower': 'bogus_tower'}, 'lr_mult': 2.0}]
        with pytest.raises(ValueError, match='bogus_tower'):
            apply_param_groups_spec(_groups(model), spec, model=model,
                                    tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})

    def test_groups_without_param_names_rejected(self):
        model = self._model()
        spec = [{'match': {'name': 'x'}, 'lr_mult': 2.0}]
        with pytest.raises(ValueError, match='param_names'):
            apply_param_groups_spec([{'params': list(model.parameters())}], spec, model=model,
                                    tower_prefixes={'vision_tower': [], 'aligner': [], 'language_model': []})


def _step_through(sched, steps):
    out = {}
    for s in steps:
        sched.optimizer.step()
        sched.step()
        out[s] = sched.optimizer.param_groups[0]['lr']
    return out


class TestResumeHorizon:
    """A resume rebuilt with a new max_steps must keep its own horizon, not be clobbered by the
    checkpoint's old one (ScheduleShapeGuardMixin); same-horizon resume stays bit-identical."""

    @pytest.mark.parametrize('cls', [CosineWarmupScheduler, LinearWarmupScheduler])
    def test_state_dict_excludes_shape(self, cls):
        s = cls(_opt(), num_warmup_steps=3, num_training_steps=30)
        sd = s.state_dict()
        assert 'num_training_steps' not in sd
        assert 'num_warmup_steps' not in sd

    @pytest.mark.parametrize('cls', [CosineWarmupScheduler, LinearWarmupScheduler])
    def test_load_ignores_legacy_shape_keys(self, cls):
        # Legacy checkpoints carried the shape attrs in state_dict; loading into a resume with
        # a new horizon must ignore those incoming keys, not just omit them on output.
        def opt():
            return torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-5)
        old = cls(opt(), num_warmup_steps=3, num_training_steps=30)
        _step_through(old, range(1, 16))
        legacy_sd = old.state_dict()
        legacy_sd.update(num_training_steps=30, num_warmup_steps=3, num_cycles=0.5)
        new = cls(opt(), num_warmup_steps=3, num_training_steps=40)
        new.load_state_dict(legacy_sd)
        assert new.num_training_steps == 40
        assert new.num_warmup_steps == 3
        lr = _step_through(new, range(16, 41))
        assert lr[40] == 0.0  # rebased to the new horizon, no resurrection past the old one

    def test_cosine_resume_rebases_to_new_horizon(self):
        def opt():
            return torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-5)
        old = CosineWarmupScheduler(opt(), num_warmup_steps=3, num_training_steps=30)
        _step_through(old, range(1, 16))
        new = CosineWarmupScheduler(opt(), num_warmup_steps=3, num_training_steps=40)
        new.load_state_dict(old.state_dict())
        assert new.num_training_steps == 40
        lr = _step_through(new, range(16, 41))
        assert lr[16] == pytest.approx(7.251019e-06, abs=1e-9)
        assert lr[40] == 0.0
        assert lr[31] > 0.0  # decays toward the NEW horizon, no resurrection past the old one

    def test_cosine_same_horizon_resume_bitwise(self):
        old = CosineWarmupScheduler(_opt(), num_warmup_steps=3, num_training_steps=30)
        _step_through(old, range(1, 16))
        resume = CosineWarmupScheduler(_opt(), num_warmup_steps=3, num_training_steps=30)
        resume.load_state_dict(old.state_dict())
        rlr = _step_through(resume, range(16, 31))
        fresh = CosineWarmupScheduler(_opt(), num_warmup_steps=3, num_training_steps=30)
        flr = _step_through(fresh, range(1, 31))
        for s in range(16, 31):
            assert rlr[s] == pytest.approx(flr[s], abs=1e-12)

    def test_linear_resume_rebases_and_clamps(self):
        old = LinearWarmupScheduler(_opt(), num_warmup_steps=3, num_training_steps=30)
        _step_through(old, range(1, 16))
        new = LinearWarmupScheduler(_opt(), num_warmup_steps=3, num_training_steps=40)
        new.load_state_dict(old.state_dict())
        assert new.num_training_steps == 40
        lr = _step_through(new, range(16, 41))
        assert lr[40] == 0.0

    def test_reverse_unguarded_clobbers(self):
        # Sensitivity: without the guard the old horizon clobbers the new one and cosine resurrects.
        from torch.optim.lr_scheduler import LambdaLR

        class Unguarded(LambdaLR):
            def __init__(self, optimizer, num_warmup_steps, num_training_steps):
                self.num_warmup_steps = num_warmup_steps
                self.num_training_steps = num_training_steps
                super().__init__(optimizer, lr_lambda=self._lam)

            def _lam(self, cur):
                if cur < self.num_warmup_steps:
                    return cur / max(1, self.num_warmup_steps)
                p = (cur - self.num_warmup_steps) / max(1, self.num_training_steps - self.num_warmup_steps)
                return max(0.0, 0.5 * (1 + math.cos(math.pi * p)))

        old = Unguarded(_opt(), 3, 30)
        _step_through(old, range(1, 16))
        new = Unguarded(_opt(), 3, 40)
        new.load_state_dict(old.state_dict())
        assert new.num_training_steps == 30  # clobbered
        lr = _step_through(new, range(16, 41))
        assert lr[40] > 0.0  # resurrected


class _MegatronLikeScheduler:
    """Minimal independent replica of megatron's OptimizerParamScheduler (linear decay).

    Only the surface restore_opt_param_scheduler touches: the live shape attrs
    (lr_decay_steps / lr_warmup_steps / wd_incr_steps), a state_dict carrying the checkpoint
    aliases, and a load_state_dict that adopts the dict and re-applies lr at the restored point.
    The lr formula is the textbook linear warmup + linear decay, hand-derived independently of
    the product code.
    """

    def __init__(self, max_lr, min_lr, lr_warmup_steps, lr_decay_steps, wd_incr_steps=0):
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.lr_warmup_steps = lr_warmup_steps
        self.lr_decay_steps = lr_decay_steps
        self.wd_incr_steps = wd_incr_steps
        self.num_steps = 0
        self.lr = self.get_lr()

    def get_lr(self):
        if self.num_steps <= self.lr_warmup_steps:
            return self.max_lr * self.num_steps / max(1, self.lr_warmup_steps)
        if self.num_steps >= self.lr_decay_steps:
            return self.min_lr
        ratio = (self.num_steps - self.lr_warmup_steps) / (self.lr_decay_steps - self.lr_warmup_steps)
        return self.max_lr + (self.min_lr - self.max_lr) * ratio

    def step(self, increment=1):
        self.num_steps += increment
        self.lr = self.get_lr()

    def state_dict(self):
        return {
            'max_lr': self.max_lr,
            'min_lr': self.min_lr,
            'num_steps': self.num_steps,
            'lr': self.lr,
            'lr_decay_steps': self.lr_decay_steps,
            'end_iter': self.lr_decay_steps,
            'decay_steps': self.lr_decay_steps,
            'lr_warmup_steps': self.lr_warmup_steps,
            'warmup_iter': self.lr_warmup_steps,
            'warmup_steps': self.lr_warmup_steps,
            'wd_incr_steps': self.wd_incr_steps,
        }

    def load_state_dict(self, sd):
        for key, value in sd.items():
            setattr(self, key, value)
        self.lr = self.get_lr()


class TestRestoreOptParamScheduler:
    """megatron-side resume (twinkle.module.scheduler._base.restore_opt_param_scheduler): a finished
    old schedule must not pin the resumed run to min_lr; the shape entries are rewritten to the live
    horizon while progress (num_steps) and the lr endpoints round-trip."""

    def test_finished_old_schedule_rebases_to_new_horizon(self):
        from twinkle.module.scheduler import restore_opt_param_scheduler
        # Old run finished its 1000-step cosine/linear horizon at step 1000 (lr == min_lr).
        old = _MegatronLikeScheduler(max_lr=1e-3, min_lr=1e-4, lr_warmup_steps=100, lr_decay_steps=1000)
        old.step(increment=1000)
        assert old.lr == 1e-4
        state = old.state_dict()
        # Resume rebuilt with a longer horizon (2000 steps, 200 warmup).
        live = _MegatronLikeScheduler(max_lr=1e-3, min_lr=1e-4, lr_warmup_steps=200, lr_decay_steps=2000)
        restore_opt_param_scheduler(live, state)
        assert live.lr_decay_steps == 2000
        assert live.lr_warmup_steps == 200
        assert live.num_steps == 1000
        # Hand-computed lr at step 1000 under the NEW plan: ratio=(1000-200)/(2000-200)=4/9.
        expected = 1e-3 + (1e-4 - 1e-3) * (800 / 1800)
        assert live.lr == pytest.approx(expected, rel=1e-9)
        assert live.lr > 1e-4  # not pinned to min_lr by the stale horizon

    def test_same_horizon_resume_recomputes_saved_lr(self):
        from twinkle.module.scheduler import restore_opt_param_scheduler
        old = _MegatronLikeScheduler(max_lr=2e-3, min_lr=1e-5, lr_warmup_steps=50, lr_decay_steps=500)
        old.step(increment=200)
        state = old.state_dict()
        live = _MegatronLikeScheduler(max_lr=2e-3, min_lr=1e-5, lr_warmup_steps=50, lr_decay_steps=500)
        restore_opt_param_scheduler(live, state)
        assert live.num_steps == 200
        assert live.lr == pytest.approx(state['lr'], rel=1e-12)

    def test_input_state_not_mutated_and_endpoints_preserved(self):
        from twinkle.module.scheduler import restore_opt_param_scheduler
        old = _MegatronLikeScheduler(
            max_lr=1e-3, min_lr=1e-4, lr_warmup_steps=100, lr_decay_steps=1000, wd_incr_steps=1000)
        old.step(increment=1000)
        state = old.state_dict()
        snapshot = dict(state)
        live = _MegatronLikeScheduler(
            max_lr=1e-3, min_lr=1e-4, lr_warmup_steps=200, lr_decay_steps=2000, wd_incr_steps=2000)
        restore_opt_param_scheduler(live, state)
        assert state == snapshot  # the caller's checkpoint dict is untouched
        assert live.max_lr == 1e-3 and live.min_lr == 1e-4
        # wd_incr_steps is a shape entry too: rewritten to the live plan, not the checkpoint's.
        assert live.wd_incr_steps == 2000
