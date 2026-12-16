# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for CrossTokenLoss (X-Token cross-tokenizer distillation loss)."""
import pytest
import torch

from twinkle.loss.cross_token import CrossTokenLoss, _PROJECTION_MATRIX_CACHE


# ---------------------------------------------------------------------------
# Fake tokenizer (duck-typed, no transformers dependency)
# ---------------------------------------------------------------------------

class FakeTokenizer:
    """Minimal tokenizer with deterministic decode/encode for unit tests.

    Token text is ``"{prefix}_{id}"`` so two tokenizers sharing a prefix
    produce exact text matches on overlapping ids, while different prefixes
    force multi-token fallback mapping.
    """

    def __init__(self, vocab_size: int, prefix: str = "tok"):
        self._vocab_size = vocab_size
        self._prefix = prefix
        self._vocab = {f"{prefix}_{i}": i for i in range(vocab_size)}
        self._id_to_token = {i: f"{prefix}_{i}" for i in range(vocab_size)}

    def __len__(self):
        return self._vocab_size

    def get_vocab(self):
        return dict(self._vocab)

    def decode(self, token_ids, skip_special_tokens=False):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return "".join(self._id_to_token.get(int(i), "") for i in token_ids)

    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for length in range(min(len(text) - i, 20), 0, -1):
                candidate = text[i:i + length]
                if candidate in self._vocab:
                    ids.append(self._vocab[candidate])
                    i += length
                    matched = True
                    break
            if not matched:
                ids.append(0)
                i += 1
        return ids


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_batch(batch=2, seq_s=6, seq_t=8, vocab_s=40, vocab_t=30):
    """Synthetic student/teacher logits + labels."""
    torch.manual_seed(0)
    student_logits = torch.randn(batch, seq_s, vocab_s)
    teacher_logits = torch.randn(batch, seq_t, vocab_t)
    labels = torch.randint(0, vocab_s, (batch, seq_s))
    labels[:, -2:] = -100
    student_input_ids = torch.randint(0, vocab_s, (batch, seq_s))
    teacher_input_ids = torch.randint(0, vocab_t, (batch, seq_t))
    return student_logits, teacher_logits, labels, student_input_ids, teacher_input_ids


def _build_loss(loss_type="pkl", **kwargs):
    student_tok = FakeTokenizer(40, prefix="tok")
    teacher_tok = FakeTokenizer(30, prefix="tok")
    defaults = dict(
        student_tokenizer=student_tok,
        teacher_tokenizer_group=[teacher_tok],
        max_length=3,
        vocab_topk=16,
        uncommon_topk=16,
        device=torch.device("cpu"),
    )
    defaults.update(kwargs)
    return CrossTokenLoss(loss_type=loss_type, **defaults)


# ---------------------------------------------------------------------------
# Tests: construction & validation
# ---------------------------------------------------------------------------

class TestCrossTokenLossInit:

    def test_invalid_loss_type_raises(self):
        with pytest.raises(ValueError, match="loss_type"):
            _build_loss(loss_type="xyz")

    def test_teacher_weights_length_mismatch(self):
        student_tok = FakeTokenizer(20, prefix="tok")
        t1 = FakeTokenizer(15, prefix="tok")
        t2 = FakeTokenizer(15, prefix="tok")
        with pytest.raises(ValueError, match="weights"):
            CrossTokenLoss(
                student_tokenizer=student_tok,
                teacher_tokenizer_group=[t1, t2],
                teacher_weights=[1.0],  # wrong length
                device=torch.device("cpu"),
            )

    def test_default_weights_sum_to_one(self):
        loss = _build_loss()
        assert sum(loss.teacher_weights) == pytest.approx(1.0)

    def test_custom_weights_normalized(self):
        loss = _build_loss(teacher_weights=[3.0])
        assert loss.teacher_weights[0] == pytest.approx(1.0)

    def test_loss_contract_attributes_and_device_agnostic_init(self):
        loss_fn = CrossTokenLoss(FakeTokenizer(20), [FakeTokenizer(20)])
        assert loss_fn.require_logits is True
        assert loss_fn.requires_full_vocab_logits is True
        assert loss_fn.require_logps is False
        assert loss_fn.device is None
        with pytest.raises(TypeError):
            CrossTokenLoss(FakeTokenizer(20), [FakeTokenizer(20)], exact_token_match_only=True)


# ---------------------------------------------------------------------------
# Tests: P-KL mode
# ---------------------------------------------------------------------------

class TestCrossTokenLossPKL:

    def test_basic_forward(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        assert result["loss"].dim() == 0
        assert torch.isfinite(result["loss"])
        assert result["loss"].item() >= 0

    def test_without_chunk_alignment(self):
        """No input_ids → fallback to min(seq_len) truncation."""
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, labels, _, _ = _make_batch()
        result = loss_fn(
            {"labels": labels},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
        )
        assert torch.isfinite(result["loss"])

    def test_reverse_kl(self):
        loss_fn = _build_loss(loss_type="pkl", reverse_kl=True)
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        assert torch.isfinite(result["loss"])

    def test_dynamic_loss_scaling(self):
        loss_fn = _build_loss(loss_type="pkl", dynamic_loss_scaling=True)
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        assert torch.isfinite(result["loss"])

    def test_gradient_flow(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        s_logits.requires_grad_(True)
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        result["loss"].backward()
        assert s_logits.grad is not None
        assert s_logits.grad.shape == s_logits.shape

    def test_num_tokens_is_tensor(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        # CrossTokenLoss already returns per-token mean losses; num_tokens=0 prevents
        # TransformersModel.calculate_loss from dividing gradients a second time.
        assert result["num_tokens"] == 0

    def test_ce_uses_preshifted_labels_without_double_shift(self):
        loss_fn = _build_loss(loss_type="pkl", kl_loss_weight=0.0, ce_loss_weight=1.0)
        torch.manual_seed(7)
        s_logits = torch.randn(1, 5, 40)
        t_logits = torch.randn(1, 5, 30)
        input_ids = torch.randint(0, 30, (1, 5))
        # Twinkle pre-shifted labels: position t predicts input_ids[t + 1]; last is -100.
        labels = torch.tensor([[1, 2, 3, -100, -100]])
        result = loss_fn(
            {"labels": labels, "input_ids": input_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[input_ids],
        )
        expected = torch.nn.functional.cross_entropy(
            s_logits.reshape(-1, 40), labels.reshape(-1), ignore_index=-100
        )
        assert result["loss"].item() == pytest.approx(expected.item(), rel=1e-5)


# ---------------------------------------------------------------------------
# Tests: H-KL mode
# ---------------------------------------------------------------------------

class TestCrossTokenLossHKL:

    def test_basic_forward(self):
        loss_fn = _build_loss(loss_type="hkl")
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        assert torch.isfinite(result["loss"])
        assert result["loss"].item() >= 0

    def test_without_chunk_alignment(self):
        loss_fn = _build_loss(loss_type="hkl")
        s_logits, t_logits, labels, _, _ = _make_batch()
        result = loss_fn(
            {"labels": labels},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
        )
        assert torch.isfinite(result["loss"])

    def test_gradient_flow(self):
        loss_fn = _build_loss(loss_type="hkl")
        s_logits, t_logits, labels, s_ids, t_ids = _make_batch()
        s_logits.requires_grad_(True)
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[t_ids],
        )
        result["loss"].backward()
        assert s_logits.grad is not None

    def test_hkl_preshifted_labels_mask_alignment(self):
        tok = FakeTokenizer(20, prefix="tok")
        loss_fn = CrossTokenLoss(
            student_tokenizer=tok,
            teacher_tokenizer_group=[tok],
            loss_type="hkl",
            ce_loss_weight=0.0,
            max_length=3,
            vocab_topk=16,
            uncommon_topk=16,
        )
        s_ids = torch.tensor([[1, 2, 3, 4]])
        # Only position 1 (predicting tok 3) is active; positions 0, 2, 3 are masked.
        # Make teacher differ everywhere except position 1 to prove no extra shift.
        labels = torch.tensor([[-100, 3, -100, -100]])
        torch.manual_seed(11)
        s_logits = torch.randn(1, 4, 20)
        t_logits = torch.randn(1, 4, 20)
        t_logits[:, 1, :] = s_logits[:, 1, :]
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_logits_group=[t_logits],
            teacher_input_ids_group=[s_ids],
        )
        assert result["loss"].item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Tests: teacher data formats
# ---------------------------------------------------------------------------

class TestCrossTokenLossTeacherFormats:

    def test_topk_logprobs_input(self):
        """vLLM-style top-k logprobs + indices → converted to full logits."""
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, _, labels, s_ids, t_ids = _make_batch()
        batch, seq_t, topk = 2, 8, 10
        teacher_topk_logprobs = torch.randn(batch, seq_t, topk)
        teacher_topk_indices = torch.randint(0, 30, (batch, seq_t, topk))
        result = loss_fn(
            {"labels": labels, "input_ids": s_ids},
            {"logits": s_logits},
            teacher_topk_logprobs_group=[teacher_topk_logprobs],
            teacher_topk_indices_group=[teacher_topk_indices],
            teacher_input_ids_group=[t_ids],
        )
        assert torch.isfinite(result["loss"])

    def test_no_teacher_raises(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, _, labels, _, _ = _make_batch()
        with pytest.raises(ValueError, match="teacher"):
            loss_fn({"labels": labels}, {"logits": s_logits})

    def test_wrong_teacher_count_raises(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, labels, _, _ = _make_batch()
        with pytest.raises(ValueError, match="expected 1"):
            loss_fn(
                {"labels": labels},
                {"logits": s_logits},
                teacher_logits_group=[t_logits, t_logits],
            )

    def test_no_labels_raises(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, _, _, _ = _make_batch()
        with pytest.raises(ValueError, match="labels"):
            loss_fn({}, {"logits": s_logits}, teacher_logits_group=[t_logits])


# ---------------------------------------------------------------------------
# Tests: multi-teacher
# ---------------------------------------------------------------------------

class TestCrossTokenLossMultiTeacher:

    def test_two_teachers(self):
        student_tok = FakeTokenizer(30, prefix="tok")
        t1 = FakeTokenizer(25, prefix="tok")
        t2 = FakeTokenizer(20, prefix="tok")
        loss_fn = CrossTokenLoss(
            student_tokenizer=student_tok,
            teacher_tokenizer_group=[t1, t2],
            teacher_weights=[0.6, 0.4],
            vocab_topk=10,
            device=torch.device("cpu"),
        )
        torch.manual_seed(1)
        s_logits = torch.randn(2, 6, 30)
        t1_logits = torch.randn(2, 7, 25)
        t2_logits = torch.randn(2, 8, 20)
        labels = torch.randint(0, 30, (2, 6))
        labels[:, -1:] = -100
        result = loss_fn(
            {"labels": labels},
            {"logits": s_logits},
            teacher_logits_group=[t1_logits, t2_logits],
        )
        assert torch.isfinite(result["loss"])


    def test_two_teachers_with_chunk_alignment(self, monkeypatch):
        """Multi-teacher mode should keep tokenizer chunk alignment enabled."""

        student_tok = FakeTokenizer(30, prefix="tok")
        t1 = FakeTokenizer(25, prefix="tok")
        t2 = FakeTokenizer(20, prefix="tok")

        loss_fn = CrossTokenLoss(
            student_tokenizer=student_tok,
            teacher_tokenizer_group=[t1, t2],
            teacher_weights=[0.6, 0.4],
            vocab_topk=10,
            device=torch.device("cpu"),
        )

        called_teacher_indices = []

        original_build_chunk_ids = loss_fn._build_chunk_ids

        def wrapped_build_chunk_ids(
                student_input_ids,
                teacher_input_ids,
                teacher_index,
                teacher_input_lengths=None,
                **kwargs,
        ):
            called_teacher_indices.append(teacher_index)
            return original_build_chunk_ids(
                student_input_ids,
                teacher_input_ids,
                teacher_index,
                teacher_input_lengths,
                **kwargs,
            )

        monkeypatch.setattr(
            loss_fn,
            "_build_chunk_ids",
            wrapped_build_chunk_ids,
        )

        torch.manual_seed(2)

        s_logits = torch.randn(2, 6, 30)
        t1_logits = torch.randn(2, 7, 25)
        t2_logits = torch.randn(2, 8, 20)

        labels = torch.randint(0, 30, (2, 6))
        labels[:, -1:] = -100

        student_ids = torch.randint(0, 30, (2, 6))
        teacher1_ids = torch.randint(0, 25, (2, 7))
        teacher2_ids = torch.randint(0, 20, (2, 8))

        result = loss_fn(
            {
                "labels": labels,
                "input_ids": student_ids,
            },
            {
                "logits": s_logits,
            },
            teacher_logits_group=[
                t1_logits,
                t2_logits,
            ],
            teacher_input_ids_group=[
                teacher1_ids,
                teacher2_ids,
            ],
        )

        assert torch.isfinite(result["loss"])

        # Both teachers should enter chunk alignment path.
        assert called_teacher_indices == [0, 1]


    def test_two_teachers_with_different_sequence_lengths_alignment(
            self, monkeypatch
    ):
        """Chunk alignment should support teachers with different lengths."""

        student_tok = FakeTokenizer(30, prefix="tok")
        t1 = FakeTokenizer(25, prefix="tok")
        t2 = FakeTokenizer(20, prefix="tok")

        loss_fn = CrossTokenLoss(
            student_tokenizer=student_tok,
            teacher_tokenizer_group=[t1, t2],
            teacher_weights=[0.5, 0.5],
            vocab_topk=10,
            device=torch.device("cpu"),
        )

        called_teacher_indices = []

        original_build_chunk_ids = loss_fn._build_chunk_ids

        def wrapped_build_chunk_ids(
                student_input_ids,
                teacher_input_ids,
                teacher_index,
                teacher_input_lengths=None,
                **kwargs,
        ):
            called_teacher_indices.append(teacher_index)
            return original_build_chunk_ids(
                student_input_ids,
                teacher_input_ids,
                teacher_index,
                teacher_input_lengths,
                **kwargs,
            )

        monkeypatch.setattr(
            loss_fn,
            "_build_chunk_ids",
            wrapped_build_chunk_ids,
        )

        torch.manual_seed(3)

        # Student length = 6
        # Teacher0 shorter = 3
        # Teacher1 longer = 10
        s_logits = torch.randn(2, 6, 30)
        t1_logits = torch.randn(2, 3, 25)
        t2_logits = torch.randn(2, 10, 20)

        labels = torch.randint(0, 30, (2, 6))
        labels[:, -1:] = -100

        student_ids = torch.randint(0, 30, (2, 6))
        teacher1_ids = torch.randint(0, 25, (2, 3))
        teacher2_ids = torch.randint(0, 20, (2, 10))

        result = loss_fn(
            {
                "labels": labels,
                "input_ids": student_ids,
            },
            {
                "logits": s_logits,
            },
            teacher_logits_group=[
                t1_logits,
                t2_logits,
            ],
            teacher_input_ids_group=[
                teacher1_ids,
                teacher2_ids,
            ],
        )

        assert torch.isfinite(result["loss"])
        assert called_teacher_indices == [0, 1]


    def test_teacher_padding_tokens_not_aligned(self):
        """Padding tokens in teacher inputs should not create alignment chunks."""

        student_tok = FakeTokenizer(30, prefix="tok")
        teacher_tok = FakeTokenizer(25, prefix="tok")

        loss_fn = CrossTokenLoss(
            student_tokenizer=student_tok,
            teacher_tokenizer_group=[teacher_tok],
            vocab_topk=10,
            device=torch.device("cpu"),
        )

        student_input_ids = torch.tensor(
            [[1, 2, 3, 4, 5]],
            dtype=torch.long,
        )

        # Teacher sequence contains two padding positions.
        teacher_input_ids = torch.tensor(
            [[1, 2, 3, 0, 0]],
            dtype=torch.long,
        )

        teacher_lengths = torch.tensor(
            [3],
            dtype=torch.long,
        )

        _, teacher_chunk_id, _ = loss_fn._build_chunk_ids(
            student_input_ids,
            teacher_input_ids,
            0,
            teacher_lengths,
        )

        # Real teacher tokens should be assigned.
        assert (teacher_chunk_id[0, :2] >= 0).any()

        # Padding positions must remain unassigned.
        assert torch.all(
            teacher_chunk_id[0, 2:] == -1
        )


# ---------------------------------------------------------------------------
# Tests: projection matrix & statistics
# ---------------------------------------------------------------------------

class TestCrossTokenLossProjection:

    def test_mapping_statistics(self):
        loss_fn = _build_loss(loss_type="pkl")
        s_logits, t_logits, labels, _, _ = _make_batch()
        # Trigger lazy build
        loss_fn({"labels": labels}, {"logits": s_logits},
                teacher_logits_group=[t_logits])
        stats = loss_fn.get_mapping_statistics(0)
        assert "exact_matched" in stats
        assert "multi_token_matched" in stats
        assert "unmatched" in stats
        assert "sparsity" in stats
        assert stats["total_student_tokens"] == 40
        # Same prefix → overlap = min(40, 30) = 30 exact matches
        assert stats["exact_matched"] == 30

    def test_different_prefix_multi_token(self):
        """Different prefixes → no exact match, multi-token fallback."""
        student_tok = FakeTokenizer(20, prefix="s")
        teacher_tok = FakeTokenizer(15, prefix="t")
        loss_fn = CrossTokenLoss(
            student_tokenizer=student_tok,
            teacher_tokenizer_group=[teacher_tok],
            max_length=4,
            vocab_topk=10,
            device=torch.device("cpu"),
        )
        s_logits = torch.randn(1, 4, 20)
        t_logits = torch.randn(1, 5, 15)
        labels = torch.randint(0, 20, (1, 4))
        loss_fn({"labels": labels}, {"logits": s_logits},
                teacher_logits_group=[t_logits])
        stats = loss_fn.get_mapping_statistics(0)
        # No exact text match between "s_X" and "t_Y"
        assert stats["exact_matched"] == 0

    def test_projection_caching(self):
        """Second instance with same tokenizers should hit the cache."""
        loss1 = _build_loss(loss_type="pkl")
        loss2 = _build_loss(loss_type="pkl")
        # Same tokenizer config → same cache key
        assert loss1._generate_cache_key() == loss2._generate_cache_key()

        s_logits, t_logits, labels, _, _ = _make_batch()
        loss1({"labels": labels}, {"logits": s_logits},
              teacher_logits_group=[t_logits])
        cache_size = len(_PROJECTION_MATRIX_CACHE)

        loss2({"labels": labels}, {"logits": s_logits},
              teacher_logits_group=[t_logits])
        # Requires no new cache entry and still builds correctly
        assert len(_PROJECTION_MATRIX_CACHE) == cache_size
        assert loss2._projection_matrices_built
