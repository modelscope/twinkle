# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for GRPO family losses and GKD loss."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from twinkle.loss import GRPOLoss, GSPOLoss, SAPOLoss, CISPOLoss, BNPOLoss, DRGRPOLoss, GKDLoss


def _make_rl_batch(batch_size=4, seq_len=8, vocab_size=20):
    """Create a synthetic RL training batch with labels, logps, old_logps, ref_logps, advantages."""
    torch.manual_seed(42)
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    for i in range(batch_size):
        labels[i, seq_len // 2:] = -100

    loss_mask = (labels != -100)
    masked_labels = labels.clone()
    masked_labels[~loss_mask] = 0
    logps = F.log_softmax(logits, dim=-1).gather(-1, masked_labels.unsqueeze(-1)).squeeze(-1)

    old_logps = logps.detach() + torch.randn_like(logps) * 0.1
    ref_logps = logps.detach() + torch.randn_like(logps) * 0.05
    advantages = torch.randn(batch_size, 1)

    inputs = {'labels': labels}
    outputs = {'logps': logps, 'logits': logits}
    return inputs, outputs, old_logps, ref_logps, advantages


class TestGRPOLoss:

    def test_basic_grpo_loss(self):
        loss_fn = GRPOLoss(epsilon=0.2)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert isinstance(result, dict) and 'loss' in result
        assert result['loss'].dim() == 0
        assert torch.isfinite(result['loss'])

    def test_grpo_no_advantages_returns_zero(self):
        """Without advantages, should return a zero loss."""
        loss_fn = GRPOLoss()
        inputs, outputs, _, _, _ = _make_rl_batch()
        result = loss_fn(inputs, outputs, advantages=None)
        assert result['loss'].item() == pytest.approx(0.0, abs=1e-6)

    def test_grpo_no_old_logps_uses_current(self):
        """Without old_logps, uses current logps → ratio=1."""
        loss_fn = GRPOLoss(epsilon=0.2)
        inputs, outputs, _, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=None, ref_logps=ref_logps, advantages=advantages)
        assert torch.isfinite(result['loss'])

    def test_grpo_kl_penalty(self):
        """With beta > 0 and ref_logps, KL penalty is added."""
        loss_fn = GRPOLoss(epsilon=0.2, beta=0.01)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert torch.isfinite(result['loss'])

    def test_grpo_no_kl_when_no_ref(self):
        loss_fn = GRPOLoss(epsilon=0.2, beta=0.01)
        inputs, outputs, old_logps, _, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=None, advantages=advantages)
        assert torch.isfinite(result['loss'])

    def test_grpo_from_logits(self):
        """When logps is None, should compute from logits."""
        loss_fn = GRPOLoss(epsilon=0.2)
        inputs, outputs, _, _, advantages = _make_rl_batch()
        outputs_no_logps = {'logits': outputs['logits']}
        result = loss_fn(inputs, outputs_no_logps, advantages=advantages)
        assert torch.isfinite(result['loss'])

    def test_grpo_list_advantages(self):
        """Advantages can be a list of floats."""
        loss_fn = GRPOLoss(epsilon=0.2)
        inputs, outputs, old_logps, _, _ = _make_rl_batch()
        adv_list = [1.0, -1.0, 0.5, -0.5]
        result = loss_fn(inputs, outputs, old_logps=old_logps, advantages=adv_list)
        assert torch.isfinite(result['loss'])

    def test_pad_variable_length_full_sequence_rows(self):
        """Unpadded per-sample rows align against a right-padded batch mask."""
        mask = torch.tensor([
            [False, True, True, False, False],
            [False, False, True, True, True],
        ])
        rows = [
            [-9.0, 0.1, 0.2],
            [-9.0, -9.0, 0.3, 0.4, 0.5],
        ]

        got = GRPOLoss()._pad_and_align_to_batch(rows, mask, mask.device, torch.float32)

        assert torch.equal(got[0], torch.tensor([0.0, 0.1, 0.2, 0.0, 0.0]))
        assert torch.equal(got[1], torch.tensor([0.0, 0.0, 0.3, 0.4, 0.5]))

    def test_pad_rejects_full_sequence_missing_a_masked_position(self):
        mask = torch.tensor([[False, False, True, True, True]])
        with pytest.raises(AssertionError, match='all masked positions'):
            GRPOLoss()._pad_and_align_to_batch([[0.1, 0.2, 0.3, 0.4]], mask, mask.device, torch.float32)

    def test_grpo_weights_sequences_equally(self):
        labels = torch.tensor([
            [1, -100, -100],
            [1, 1, 1],
        ])
        logps = torch.zeros_like(labels, dtype=torch.float32)
        inputs = {'labels': labels}
        outputs = {'logps': logps}
        advantages = torch.tensor([[1.0], [3.0]])

        result = GRPOLoss()(
            inputs,
            outputs,
            old_logps=logps,
            advantages=advantages,
        )

        assert result['loss'].item() == pytest.approx(-2.0)

    def test_grpo_entropy_coef(self):
        loss_fn = GRPOLoss(epsilon=0.2, entropy_coef=0.01)
        inputs, outputs, old_logps, _, advantages = _make_rl_batch()
        outputs_with_ent = {**outputs, 'entropies': torch.rand(4, 8)}
        result = loss_fn(inputs, outputs_with_ent, old_logps=old_logps, advantages=advantages)
        assert torch.isfinite(result['loss'])

    def test_grpo_entropy_coef_requires_entropies(self):
        loss_fn = GRPOLoss(entropy_coef=0.01)
        inputs, outputs, old_logps, _, advantages = _make_rl_batch()
        with pytest.raises(AssertionError, match='entropies'):
            loss_fn(inputs, outputs, old_logps=old_logps, advantages=advantages)


class TestGSPOLoss:

    def test_basic_gspo(self):
        loss_fn = GSPOLoss(epsilon=0.2)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert isinstance(result, dict) and 'loss' in result
        assert torch.isfinite(result['loss'])


class TestSAPOLoss:

    def test_basic_sapo(self):
        loss_fn = SAPOLoss(epsilon=0.2, tau_pos=1.0, tau_neg=1.0)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert isinstance(result, dict) and 'loss' in result
        assert torch.isfinite(result['loss'])


class TestCISPOLoss:

    def test_basic_cispo(self):
        loss_fn = CISPOLoss(epsilon=0.2)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert isinstance(result, dict) and 'loss' in result
        assert torch.isfinite(result['loss'])

    @pytest.mark.parametrize('epsilon_high, expected_weight', [(None, 1.2), (4.0, float(torch.e))])
    def test_cispo_truncates_at_epsilon_high(self, epsilon_high, expected_weight):
        # every token has ratio e; the stop-gradient weight is min(ratio, 1 + epsilon_high)
        loss_fn = CISPOLoss(epsilon=0.2, epsilon_high=epsilon_high)
        labels = torch.tensor([[1, 2, 3, -100]])
        logps = torch.full((1, 4), -2.0, requires_grad=True)
        old_logps = torch.full((1, 3), -3.0)  # response-only form
        result = loss_fn({'labels': labels}, {'logps': logps}, old_logps=old_logps, advantages=[1.0])
        result['loss'].backward()
        expected = torch.tensor([[-expected_weight / 3] * 3 + [0.0]])
        assert torch.allclose(logps.grad, expected, atol=1e-5)


class TestBNPOLoss:

    def test_basic_bnpo(self):
        loss_fn = BNPOLoss(epsilon=0.2)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert isinstance(result, dict) and 'loss' in result
        assert torch.isfinite(result['loss'])


class TestDRGRPOLoss:

    def test_basic_dr_grpo(self):
        loss_fn = DRGRPOLoss(epsilon=0.2, max_completion_length=10)
        inputs, outputs, old_logps, ref_logps, advantages = _make_rl_batch()
        result = loss_fn(inputs, outputs, old_logps=old_logps, ref_logps=ref_logps, advantages=advantages)
        assert isinstance(result, dict) and 'loss' in result
        assert torch.isfinite(result['loss'])


class TestGKDLoss:

    def test_basic_gkd_full_teacher(self):
        """GKD with full-vocabulary teacher logits."""
        loss_fn = GKDLoss(beta=0.5, temperature=2.0, chunk_size=64)
        torch.manual_seed(42)
        batch, seq, vocab = 2, 4, 16
        student_logits = torch.randn(batch, seq, vocab)
        teacher_logits = torch.randn(batch, seq, vocab)
        labels = torch.randint(0, vocab, (batch, seq))
        labels[:, seq // 2:] = -100

        inputs = {'labels': labels}
        outputs = {'logits': student_logits}
        result = loss_fn(inputs, outputs, teacher_logits=teacher_logits)
        assert isinstance(result, dict) and 'loss' in result
        assert torch.isfinite(result['loss'])

    def test_gkd_topk_teacher(self):
        """GKD with top-k reduced teacher logits."""
        loss_fn = GKDLoss(beta=0.5, temperature=2.0, chunk_size=64)
        torch.manual_seed(42)
        batch, seq, vocab = 2, 4, 16
        student_logits = torch.randn(batch, seq, vocab)
        teacher_logits = torch.randn(batch, seq, vocab)
        labels = torch.randint(0, vocab, (batch, seq))
        labels[:, seq // 2:] = -100

        inputs = {'labels': labels}
        outputs = {'logits': student_logits}
        result = loss_fn(inputs, outputs, teacher_logits=teacher_logits, topk=5)
        assert torch.isfinite(result['loss'])

    def test_gkd_remote_api_teacher(self):
        """GKD with remote API teacher (topk logprobs + indices)."""
        loss_fn = GKDLoss(beta=0.5, temperature=2.0, chunk_size=64)
        torch.manual_seed(42)
        batch, seq, vocab, k = 2, 4, 16, 5
        student_logits = torch.randn(batch, seq, vocab)
        teacher_topk_indices = torch.randint(0, vocab, (batch, seq, k))
        teacher_topk_logprobs = torch.randn(batch, seq, k)
        labels = torch.randint(0, vocab, (batch, seq))
        labels[:, seq // 2:] = -100

        inputs = {'labels': labels}
        outputs = {'logits': student_logits}
        result = loss_fn(inputs, outputs,
                         teacher_topk_logprobs=teacher_topk_logprobs,
                         teacher_topk_indices=teacher_topk_indices)
        assert torch.isfinite(result['loss'])

    def test_gkd_forward_kl(self):
        """beta=0 → forward KL(S || T)."""
        loss_fn = GKDLoss(beta=0.0, temperature=1.0, chunk_size=64)
        torch.manual_seed(42)
        batch, seq, vocab = 2, 4, 16
        student_logits = torch.randn(batch, seq, vocab)
        teacher_logits = torch.randn(batch, seq, vocab)
        labels = torch.randint(0, vocab, (batch, seq))

        result = loss_fn({'labels': labels}, {'logits': student_logits}, teacher_logits=teacher_logits)
        assert torch.isfinite(result['loss'])

    def test_gkd_reverse_kl(self):
        """beta=1 → reverse KL(T || S)."""
        loss_fn = GKDLoss(beta=1.0, temperature=1.0, chunk_size=64)
        torch.manual_seed(42)
        batch, seq, vocab = 2, 4, 16
        student_logits = torch.randn(batch, seq, vocab)
        teacher_logits = torch.randn(batch, seq, vocab)
        labels = torch.randint(0, vocab, (batch, seq))

        result = loss_fn({'labels': labels}, {'logits': student_logits}, teacher_logits=teacher_logits)
        assert torch.isfinite(result['loss'])

    def test_gkd_invalid_beta(self):
        with pytest.raises(ValueError, match='beta'):
            GKDLoss(beta=-0.1)

    def test_gkd_invalid_temperature(self):
        with pytest.raises(ValueError, match='temperature'):
            GKDLoss(temperature=0)

    @pytest.mark.parametrize('kwargs', [
        {'distill_temperature': 0.7},
        {'sampling_temperature': 0.7},
    ])
    def test_gkd_rejects_split_temperature_parameters(self, kwargs):
        with pytest.raises(TypeError, match='unexpected keyword argument'):
            GKDLoss(**kwargs)

    def test_gkd_no_teacher_raises(self):
        loss_fn = GKDLoss()
        labels = torch.randint(0, 10, (2, 4))
        with pytest.raises(AssertionError):
            loss_fn({'labels': labels}, {'logits': torch.randn(2, 4, 10)})

    def test_gkd_no_ignored_tokens(self):
        """When all tokens are valid."""
        loss_fn = GKDLoss(beta=0.5, temperature=2.0, chunk_size=64)
        torch.manual_seed(42)
        batch, seq, vocab = 2, 4, 16
        student_logits = torch.randn(batch, seq, vocab)
        teacher_logits = torch.randn(batch, seq, vocab)
        labels = torch.randint(0, vocab, (batch, seq))

        result = loss_fn({'labels': labels}, {'logits': student_logits}, teacher_logits=teacher_logits)
        assert torch.isfinite(result['loss'])


class TestGRPOValidateInputs:
    """Pre-forward validation must match the in-loss alignment rules."""

    @staticmethod
    def _batch():
        # Two trainable positions per row, at indices 2 and 3, so a length-3
        # row cannot be read as the full-sequence form (index 3 is missing).
        labels = torch.tensor([[-100, -100, 0, 0], [-100, -100, 0, 0]])
        return [{'labels': labels}, {'labels': labels}]

    def test_accepts_response_only_scalar_and_full_length(self):
        loss_fn = GRPOLoss()
        inputs = self._batch()
        loss_fn.validate_inputs(inputs, old_logps=[[0.1, 0.2], [0.3, 0.4]])
        loss_fn.validate_inputs(inputs, old_logps=[[0.1], [0.2]])
        loss_fn.validate_inputs(inputs, old_logps=torch.zeros(2, 4))

    def test_rejects_ragged_length_before_forward(self):
        loss_fn = GRPOLoss()
        inputs = self._batch()
        with pytest.raises(AssertionError, match='data/mask length mismatch at sample 1'):
            loss_fn.validate_inputs(inputs, old_logps=[[0.1, 0.2], [0.3, 0.4, 0.5]])

    def test_rejects_ragged_advantages(self):
        loss_fn = GRPOLoss()
        inputs = self._batch()
        with pytest.raises(AssertionError, match='data/mask length mismatch'):
            loss_fn.validate_inputs(inputs, advantages=[1.0, [1.0, 2.0, 3.0]])

    @pytest.mark.parametrize('field', ['old_logps', 'ref_logps', 'advantages'])
    @pytest.mark.parametrize('representation', ['list', 'tuple', 'tensor', 'numpy'])
    @pytest.mark.parametrize('labels,n_sample,supported', [
        ([-100, -100, 0, 0, -100], 0, False),
        ([-100, -100, 0, 0, -100], 1, True),
        ([-100, -100, 0, 0, -100], 2, True),
        ([-100, -100, 0, 0, -100], 3, False),
        ([-100, -100, 0, 0, -100], 4, True),
        ([-100, -100, 0, 0, -100], 5, True),
        ([-100, -100, 0, 0, -100], 6, True),
        ([-100, -100, -100], 0, True),
        ([-100, -100, -100], 1, True),
        ([-100, -100, -100], 2, True),
    ])
    def test_preflight_and_loss_agree_on_alignment(self, labels, n_sample, supported, representation, field):
        loss_fn = GRPOLoss(beta=0.1)
        inputs = {'labels': torch.tensor(labels)}
        outputs = {'logps': torch.zeros(1, len(labels), requires_grad=True)}
        data = [[0.1] * n_sample]
        if representation == 'tuple':
            data = tuple(tuple(row) for row in data)
        elif representation == 'tensor':
            data = torch.tensor(data)
        elif representation == 'numpy':
            data = np.asarray(data, dtype=np.float32)
        kwargs = {'advantages': [1.0], field: data}

        if not supported:
            with pytest.raises(AssertionError, match='data/mask length mismatch at sample 0'):
                loss_fn.validate_inputs([inputs], **kwargs)
            with pytest.raises(AssertionError, match='data/mask length mismatch at sample 0'):
                loss_fn(inputs, outputs, **kwargs)
            return

        loss_fn.validate_inputs([inputs], **kwargs)
        result = loss_fn(inputs, outputs, **kwargs)
        assert torch.isfinite(result['loss'])
        result['loss'].backward()
        assert torch.isfinite(outputs['logps'].grad).all()


def _vocab_parallel_gkd_data():
    torch.manual_seed(1234)
    batch, seq, vocab = 2, 4, 16
    student = torch.randn(batch, seq, vocab)
    teacher = torch.randn(batch, seq, vocab)
    labels = torch.tensor([[0, 1, 2, -100], [3, 4, -100, -100]])
    return student, teacher, labels


def _vocab_parallel_gkd_cases():
    return [
        {'kind': 'full_wrapped', 'beta': 0.0, 'apply_sft': False},
        {'kind': 'full_wrapped', 'beta': 0.5, 'apply_sft': False},
        {'kind': 'full_wrapped', 'beta': 1.0, 'apply_sft': False},
        {'kind': 'full_wrapped', 'beta': 0.5, 'apply_sft': True},
        {'kind': 'topk', 'beta': 0.5, 'apply_sft': False, 'topk': 4},
        {'kind': 'full_fallback', 'beta': 0.5, 'apply_sft': False},
        {'kind': 'full_tensor', 'beta': 0.5, 'apply_sft': False},
    ]


def _vocab_parallel_gkd_worker(rank, init_file, out_prefix):
    import sys
    from types import ModuleType, SimpleNamespace

    import torch.distributed as dist

    from twinkle.utils.vocab_parallel import VocabParallelRow

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        if 'megatron.core' not in sys.modules:
            megatron = ModuleType('megatron')
            core = ModuleType('megatron.core')
            megatron.core = core
            sys.modules['megatron'] = megatron
            sys.modules['megatron.core'] = core
        else:
            import megatron.core as core
        fake_mpu = SimpleNamespace(
            get_tensor_model_parallel_world_size=lambda: 2,
            get_tensor_model_parallel_rank=lambda: rank,
            get_tensor_model_parallel_group=lambda: None,
        )
        core.parallel_state = fake_mpu
        sys.modules['megatron.core.parallel_state'] = fake_mpu

        student_full, teacher_full, labels = _vocab_parallel_gkd_data()
        local_vocab = student_full.shape[-1] // 2
        start = rank * local_vocab
        teacher_rows_full = [teacher_full[0, :3], teacher_full[1, :2]]
        teacher_rows = [
            VocabParallelRow([row[..., :local_vocab], row[..., local_vocab:]])
            for row in teacher_rows_full
        ]
        cases = _vocab_parallel_gkd_cases()
        results = []
        for case in cases:
            kind, beta, apply_sft = case['kind'], case['beta'], case['apply_sft']
            student_local = student_full[..., start:start + local_vocab].clone().requires_grad_(True)
            loss_fn = GKDLoss(beta=beta, temperature=1.2, chunk_size=2, sft_alpha=0.25)
            if kind == 'full_tensor':
                teacher_arg = teacher_full
            elif kind == 'full_fallback':
                teacher_arg = teacher_rows_full
            else:
                teacher_arg = teacher_rows
            loss = loss_fn(
                {'labels': labels},
                {'logits': student_local},
                teacher_logits=teacher_arg,
                topk=case.get('topk'),
                apply_sft_loss=apply_sft,
                _vocab_parallel_logits=True)['loss']
            loss.backward()
            results.append((loss.detach().clone(), student_local.grad.detach().clone()))
        torch.save(results, f'{out_prefix}-{rank}.pt')
    finally:
        dist.destroy_process_group()


def test_gkd_vocab_parallel_matches_full_reference(tmp_path):
    import torch.multiprocessing as mp

    student_full, teacher_full, labels = _vocab_parallel_gkd_data()
    teacher_rows_full = [teacher_full[0, :3], teacher_full[1, :2]]
    cases = _vocab_parallel_gkd_cases()
    expected = []
    for case in cases:
        student_ref = student_full.clone().requires_grad_(True)
        loss_fn = GKDLoss(beta=case['beta'], temperature=1.2, chunk_size=2, sft_alpha=0.25)
        teacher_arg = teacher_full if case['kind'] == 'full_tensor' else teacher_rows_full
        loss = loss_fn(
            {'labels': labels},
            {'logits': student_ref},
            teacher_logits=teacher_arg,
            topk=case.get('topk'),
            apply_sft_loss=case['apply_sft'])['loss']
        loss.backward()
        expected.append((loss.detach().clone(), student_ref.grad.detach().clone()))

    out_prefix = str(tmp_path / 'shards')
    init_file = str(tmp_path / 'gloo')
    mp.spawn(_vocab_parallel_gkd_worker, args=(init_file, out_prefix), nprocs=2, join=True)
    shards = [torch.load(f'{out_prefix}-{rank}.pt', weights_only=True) for rank in range(2)]
    local_vocab = student_full.shape[-1] // 2
    for case_idx, (expected_loss, expected_grad) in enumerate(expected):
        for rank in range(2):
            actual_loss, actual_grad = shards[rank][case_idx]
            torch.testing.assert_close(actual_loss, expected_loss, atol=1e-5, rtol=1e-4)
            start = rank * local_vocab
            torch.testing.assert_close(
                actual_grad, expected_grad[..., start:start + local_vocab], atol=1e-5, rtol=1e-4)


def test_gkd_rejects_vocab_parallel_teacher_rows_with_full_student_logits(monkeypatch):
    from twinkle.loss import gkd as gkd_module
    from twinkle.utils.vocab_parallel import VocabParallelRow

    monkeypatch.setattr(gkd_module, 'vocab_parallel_context', lambda: (None, 0, 1))
    labels = torch.tensor([[0, 1, -100]])
    row = VocabParallelRow([torch.zeros(2, 8), torch.zeros(2, 8)])
    with pytest.raises(ValueError, match='vocab-parallel teacher rows'):
        GKDLoss(beta=0.5)(
            {'labels': labels},
            {'logits': torch.randn(1, 3, 16)},
            teacher_logits=[row])


def _vocab_parallel_precision_worker(rank, init_file, out_prefix):
    import sys
    from types import ModuleType, SimpleNamespace

    import torch.distributed as dist
    import torch.nn.functional as F

    from twinkle.utils.vocab_parallel import vocab_parallel_cross_entropy, vocab_parallel_log_softmax

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        if 'megatron.core' not in sys.modules:
            megatron = ModuleType('megatron')
            core = ModuleType('megatron.core')
            megatron.core = core
            sys.modules['megatron'] = megatron
            sys.modules['megatron.core'] = core
        else:
            import megatron.core as core
        fake_mpu = SimpleNamespace(
            get_tensor_model_parallel_world_size=lambda: 2,
            get_tensor_model_parallel_rank=lambda: rank,
            get_tensor_model_parallel_group=lambda: None,
        )
        core.parallel_state = fake_mpu
        sys.modules['megatron.core.parallel_state'] = fake_mpu

        torch.manual_seed(2025)
        vocab = 65536
        x = torch.randn(2, vocab, dtype=torch.bfloat16)
        local_vocab = vocab // 2
        start = rank * local_vocab
        x_local = x[:, start:start + local_vocab].clone()
        expected_dense = F.log_softmax(x, dim=-1)
        log_probs = vocab_parallel_log_softmax(x_local)
        labels = torch.tensor([3, 65500], dtype=torch.long)
        ce = vocab_parallel_cross_entropy(labels, x_local)
        torch.save({
            'log_probs': log_probs,
            'ce': ce,
            'dense_log_probs': expected_dense[:, start:start + local_vocab],
            'dense_ce': F.cross_entropy(x, labels),
        }, f'{out_prefix}-{rank}.pt')
    finally:
        dist.destroy_process_group()


def test_vocab_parallel_low_precision_normalization_matches_dense(tmp_path):
    import torch.multiprocessing as mp

    out_prefix = str(tmp_path / 'precision')
    init_file = str(tmp_path / 'gloo')
    mp.spawn(_vocab_parallel_precision_worker, args=(init_file, out_prefix), nprocs=2, join=True)
    shards = [torch.load(f'{out_prefix}-{rank}.pt', weights_only=True) for rank in range(2)]
    torch.manual_seed(2025)
    vocab = 65536
    x = torch.randn(2, vocab, dtype=torch.bfloat16)
    ref_fp32 = torch.log_softmax(x.float(), dim=-1)
    dense = torch.log_softmax(x, dim=-1)
    actual = torch.cat([shards[0]['log_probs'], shards[1]['log_probs']], dim=-1)
    actual_err = (actual.float() - ref_fp32).abs().max().item()
    dense_err = (dense.float() - ref_fp32).abs().max().item()
    assert actual_err <= dense_err + 1e-2, (actual_err, dense_err)
    labels = torch.tensor([3, 65500], dtype=torch.long)
    ref_ce = torch.nn.functional.cross_entropy(x.float(), labels)
    dense_ce = shards[0]['dense_ce']
    actual_ce = shards[0]['ce']
    assert abs(actual_ce.float().item() - ref_ce.item()) <= abs(dense_ce.float().item() - ref_ce.item()) + 0.15


def test_gkd_releases_local_ipc_refs_on_empty_response_early_exit(monkeypatch):
    from twinkle.loss import gkd as gkd_module
    from twinkle.utils.ipc import CudaIpcRef
    from twinkle.utils.vocab_parallel import VocabParallelRow

    released = []
    monkeypatch.setattr(gkd_module, 'release_cuda_ipc_refs',
                        lambda refs: released.append([ref.row_key for ref in refs]))
    labels = torch.tensor([[-100, -100]])
    student = torch.randn(1, 2, 16)

    monkeypatch.setattr(gkd_module, 'vocab_parallel_context', lambda: (None, 0, 1))
    direct = CudaIpcRef((None, ()), 'cpu', row_key='direct-0')
    loss = GKDLoss(beta=0.5)({'labels': labels}, {'logits': student}, teacher_logits=[direct])['loss']
    assert loss.item() == 0.0
    assert released == [['direct-0']]

    released.clear()
    monkeypatch.setattr(gkd_module, 'vocab_parallel_context', lambda: (None, 0, 2))
    shards = [CudaIpcRef((None, ()), 'cpu', row_key='shard-0'),
              CudaIpcRef((None, ()), 'cpu', row_key='shard-1')]
    row = VocabParallelRow(shards)
    student_local = torch.randn(1, 2, 8)
    loss = GKDLoss(beta=0.5)(
        {'labels': labels}, {'logits': student_local}, teacher_logits=[row], _vocab_parallel_logits=True)['loss']
    assert loss.item() == 0.0
    assert released == [['shard-0']]


class TestReferenceKLPerToken:
    """k3 KL estimator ``expm1(d) - d`` (twinkle.loss.utils.reference_kl_per_token).

    Independent oracle: the Taylor series ``d^2/2 + d^3/6 + d^4/24`` evaluated in float64 from the
    *actual* fp32 difference ``d = ref_logps - logps`` (the next term is < |d|^5/120, negligible).
    A naive ``exp(d) - 1 - d`` loses the small difference to fp32 cancellation: at |d|=1e-4 the
    exp-1 form rounds to exactly 0 (100% relative error), while expm1 stays within ~7e-4.
    """

    @pytest.mark.parametrize('delta', [1e-3, 1e-4, -1e-3, -1e-4])
    def test_small_delta_matches_taylor_oracle(self, delta):
        from twinkle.loss.utils import reference_kl_per_token
        logps = torch.full((4, 6), -2.0, dtype=torch.float32)
        ref_logps = logps + delta
        d = (ref_logps - logps).double()
        oracle = d**2 / 2 + d**3 / 6 + d**4 / 24
        got = reference_kl_per_token(ref_logps, logps).double()
        torch.testing.assert_close(got, oracle, rtol=2e-3, atol=0)

    def test_naive_exp_minus_one_is_less_accurate(self):
        # Demonstrates the failure surface the expm1 implementation kills: at |d|=1e-4 the
        # cancellation-prone form collapses to 0 while the Taylor oracle is ~5e-9.
        from twinkle.loss.utils import reference_kl_per_token
        logps = torch.full((2, 3), -2.0, dtype=torch.float32)
        ref_logps = logps + 1e-4
        d = torch.clamp(ref_logps - logps, -20.0, 20.0)
        naive = torch.clamp(torch.exp(d) - 1 - d, -10.0, 10.0)
        oracle = (ref_logps - logps).double()**2 / 2
        assert naive.double().max().item() == 0.0
        assert reference_kl_per_token(ref_logps, logps).double().min().item() > 0.5 * oracle.min().item()

    @pytest.mark.parametrize('delta', [30.0, -30.0])
    def test_large_delta_is_clamped(self, delta):
        from twinkle.loss.utils import reference_kl_per_token
        logps = torch.zeros(2, 2)
        ref_logps = logps + delta
        got = reference_kl_per_token(ref_logps, logps)
        # d clamps to +/-20; expm1(20)-20 and expm1(-20)+20 both exceed the +/-10 output clamp.
        assert torch.all(got == 10.0)

    def test_tiny_delta_stays_nonnegative(self):
        from twinkle.loss.utils import reference_kl_per_token
        logps = torch.full((1, 8), -1.0)
        deltas = torch.tensor([1e-7, -1e-7, 1e-6, -1e-6, 0.0, 5e-8, -5e-8, 1e-8]).reshape(1, 8)
        got = reference_kl_per_token(logps + deltas, logps)
        assert torch.all(got >= 0.0)

    def test_grpo_beta_penalty_consumes_k3(self):
        # Reachable path: GRPOLoss._reduce_loss adds beta * reference_kl_per_token (grpo.py:502-504).
        # With old_logps == logps the ratio is 1, so per-token loss is -adv + beta * k3; the default
        # aggregation is sequence-mean then batch-mean. Oracle uses math.expm1 in float64.
        import math
        labels = torch.tensor([[1, -100, -100], [1, 1, 1]])
        logps = torch.zeros(2, 3)
        delta = 0.05
        ref_logps = logps + delta
        advantages = torch.tensor([[1.0], [3.0]])
        beta = 0.1
        result = GRPOLoss(beta=beta)(
            {'labels': labels}, {'logps': logps}, old_logps=logps, ref_logps=ref_logps, advantages=advantages)
        mask = labels != -100
        d = (ref_logps - logps).double()
        k3 = torch.tensor([[math.expm1(float(x)) - float(x) for x in row] for row in d])
        per_token = -advantages + beta * k3
        seq_mean = (per_token * mask).sum(1) / mask.sum(1)
        assert result['loss'].item() == pytest.approx(seq_mean.mean().item(), abs=1e-6)
