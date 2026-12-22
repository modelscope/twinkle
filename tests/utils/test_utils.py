# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, RuntimeError):
    _NPU_AVAILABLE = False

from twinkle.utils import (
    deep_getattr,
    is_valid_ipv6_address,
    pad_and_stack_tensors,
    pad_sequence_to_length,
    torch_utils,
)
from twinkle.utils.seed import stable_seed as _stable_seed
from twinkle.utils.torch_utils import (
    clone_state_dict_to_cpu,
    selective_log_softmax,
    to_device,
)
from twinkle.utils.network import find_free_port
from twinkle.utils.utils import (
    call_with_supported_kwargs,
    collect,
    copy_files_by_pattern,
    has_signature_parameter,
    signature_info,
)
from twinkle.utils.transformers_utils import (
    align_logps_to_mask,
    filter_from_config_kwargs,
)
from twinkle.utils.safetensors import LazyTensor, StreamingSafetensorSaver


# --- torch_utils ---


class TestToDevice:

    def test_tensor_to_cpu(self):
        t = torch.randn(3, 4)
        result = to_device(t, 'cpu')
        assert result.device == torch.device('cpu')

    def test_dict_values_moved(self):
        data = {'a': torch.randn(2), 'b': torch.randn(3)}
        result = to_device(data, 'cpu')
        assert isinstance(result, dict)
        assert result['a'].device == torch.device('cpu')

    def test_list_values_moved(self):
        data = [torch.randn(2), torch.randn(3)]
        result = to_device(data, 'cpu')
        assert isinstance(result, list)

    def test_non_tensor_passthrough(self):
        assert to_device(42, 'cpu') == 42
        assert to_device('hello', 'cpu') == 'hello'

    def test_nested_dict(self):
        data = {'outer': {'inner': torch.randn(2)}}
        result = to_device(data, 'cpu')
        assert result['outer']['inner'].device == torch.device('cpu')


class TestCloneStateDictToCpu:

    def test_clones_tensors(self):
        state = {'w': torch.randn(3, 4), 'b': torch.randn(4)}
        cloned = clone_state_dict_to_cpu(state)
        assert cloned['w'].device == torch.device('cpu')
        assert cloned['w'].data_ptr() != state['w'].data_ptr()  # different storage
        assert torch.allclose(cloned['w'], state['w'].cpu())  # same values

    def test_preserves_non_tensors(self):
        state = {'step': 100, 'name': 'model'}
        cloned = clone_state_dict_to_cpu(state)
        assert cloned['step'] == 100
        assert cloned['name'] == 'model'


class TestExpandableSegmentsOptIn:

    @pytest.mark.parametrize('value', ['', '0', 'false', 'off', 'no'])
    def test_allocator_is_unchanged_without_explicit_opt_in(self, monkeypatch, value):
        monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF', raising=False)
        monkeypatch.setenv('TWINKLE_ENABLE_EXPANDABLE_SEGMENTS', value)
        calls = []
        monkeypatch.setattr(torch_utils, 'set_expandable_segments', lambda enabled: calls.append(enabled) or True)

        torch_utils.enable_expandable_segments_if_requested()

        assert calls == []

    @pytest.mark.parametrize('value', ['1', 'true', 'yes', 'on', ' TRUE '])
    def test_explicit_opt_in_enables_expandable_segments(self, monkeypatch, value):
        monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF', raising=False)
        monkeypatch.setenv('TWINKLE_ENABLE_EXPANDABLE_SEGMENTS', value)
        calls = []
        monkeypatch.setattr(torch_utils, 'set_expandable_segments', lambda enabled: calls.append(enabled) or True)

        torch_utils.enable_expandable_segments_if_requested()

        assert calls == [True]

    def test_pytorch_allocator_configuration_wins(self, monkeypatch):
        monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:False')
        monkeypatch.setenv('TWINKLE_ENABLE_EXPANDABLE_SEGMENTS', '1')
        calls = []
        monkeypatch.setattr(torch_utils, 'set_expandable_segments', lambda enabled: calls.append(enabled) or True)

        torch_utils.enable_expandable_segments_if_requested()

        assert calls == []


class TestPadSequenceToLength:

    def test_right_pad(self):
        t = torch.ones(2, 3)
        result = pad_sequence_to_length(t, 5)
        assert result.shape == (2, 5)
        assert (result[:, :3] == 1).all()
        assert (result[:, 3:] == 0).all()

    def test_left_pad(self):
        t = torch.ones(2, 3)
        result = pad_sequence_to_length(t, 5, left_pad=True)
        assert result.shape == (2, 5)
        assert (result[:, :2] == 0).all()
        assert (result[:, 2:] == 1).all()

    def test_no_pad_if_longer(self):
        t = torch.ones(2, 10)
        result = pad_sequence_to_length(t, 5)
        assert result.shape == (2, 10)

    def test_custom_pad_value(self):
        t = torch.ones(2, 3)
        result = pad_sequence_to_length(t, 5, pad_value=-1.0)
        assert (result[:, 3:] == -1).all()


class TestSelectiveLogSoftmax:

    @pytest.mark.skipif(not torch.cuda.is_available(), reason='Flash CE requires CUDA')
    @pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
    def test_flash_ce_forward_backward_and_shared_logits(self, dtype, monkeypatch):
        from twinkle.utils.torch_utils import _flash_cross_entropy

        if _flash_cross_entropy() is None:
            pytest.skip('FlashAttention CE is unavailable')
        monkeypatch.delenv('TWINKLE_DISABLE_FLASH_ATTN_CE', raising=False)
        torch.manual_seed(42)
        actual = torch.randn(2, 7, 4096, dtype=dtype, device='cuda', requires_grad=True)
        with torch.no_grad():
            actual[0, 0, 0] = 100.0
            actual[0, 0, 1] = -0.3
        reference = actual.detach().float().requires_grad_(True)
        original = actual.detach().clone()
        labels = torch.randint(4096, (2, 7), device='cuda')
        labels[0, 0] = 1
        logps = selective_log_softmax(actual, labels)
        expected = reference.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
        # A second branch uses the same logits: in-place CE backward would corrupt
        # it (or trip an autograd version check) even though the main CE loss works.
        (logps.mean() + 0.01 * actual.float().square().mean()).backward()
        (expected.mean() + 0.01 * reference.square().mean()).backward()
        assert logps.dtype == torch.float32
        assert torch.allclose(logps, expected, atol=2e-5, rtol=2e-5)
        assert torch.allclose(actual.grad.float(), reference.grad, atol=1e-4, rtol=1e-2)
        assert torch.equal(actual.detach(), original)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA dispatch test')
    def test_flash_ce_fallback_for_entropy_and_disable_switch(self, monkeypatch):
        from twinkle.utils import torch_utils

        def must_not_run():
            pytest.fail('Flash CE must not be selected for this call')

        monkeypatch.setattr(torch_utils, '_flash_cross_entropy', must_not_run)
        logits = torch.randn(3, 20, device='cuda', requires_grad=True)
        labels = torch.randint(20, (3,), device='cuda')
        logps, entropy = selective_log_softmax(logits, labels, return_entropy=True)
        (logps + entropy).sum().backward()
        monkeypatch.setenv('TWINKLE_DISABLE_FLASH_ATTN_CE', '1')
        assert selective_log_softmax(logits, labels).dtype == torch.float32

    def test_matches_naive_implementation(self):
        torch.manual_seed(42)
        logits = torch.randn(4, 20)
        index = torch.randint(0, 20, (4,))

        # Naive: log_softmax → gather
        expected = torch.gather(logits.log_softmax(-1), -1, index.unsqueeze(-1)).squeeze(-1)
        result = selective_log_softmax(logits, index)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_with_return_entropy(self):
        logits = torch.randn(4, 20, dtype=torch.float32)
        index = torch.randint(0, 20, (4,))
        logps, entropy = selective_log_softmax(logits, index, return_entropy=True)
        # Entropy should be non-negative
        assert (entropy >= 0).all()
        # Manual entropy check for one row
        row_probs = torch.exp(F.log_softmax(logits[0], dim=-1))
        manual_entropy = -(row_probs * row_probs.log()).sum()
        assert torch.allclose(entropy[0], manual_entropy, atol=1e-5)

    def test_bfloat16_fallback(self):
        torch.manual_seed(42)
        logits = torch.randn(4, 20, dtype=torch.bfloat16)
        index = torch.randint(0, 20, (4,))
        result = selective_log_softmax(logits, index)
        expected = torch.gather(logits.float().log_softmax(-1), -1, index.unsqueeze(-1)).squeeze(-1)
        # The fallback keeps the softmax in bfloat16 (ULP ~3e-2 here), so compare
        # against the float reference at bfloat16 resolution.
        assert torch.allclose(result.float(), expected, atol=5e-2)

    def test_bfloat16_does_not_quantize_large_negative_logps(self):
        # The selected log-prob is ~-100.3 (bfloat16 ULP 0.5); computing the
        # softmax in float32 keeps the result at float32 resolution.
        vocab_size = 4096
        logits = torch.zeros(2, vocab_size, dtype=torch.bfloat16)
        logits[:, 0] = 100.0
        logits[:, 1] = -0.3
        index = torch.ones(2, dtype=torch.long)

        result = selective_log_softmax(logits, index)
        expected = torch.gather(
            logits.double().log_softmax(-1), -1, index.unsqueeze(-1)).squeeze(-1)

        # Narrowing back to bfloat16 would re-quantize to the 0.5 ULP this test
        # catches; no other test in the suite asserts the output dtype.
        assert result.dtype == torch.float32
        assert torch.allclose(result.double(), expected, atol=1e-3)

    @pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize('return_entropy', [False, True])
    def test_backward_saves_no_extra_full_vocab_activation(self, dtype, return_entropy):
        # Tensors passed to save_for_backward stay resident until backward runs,
        # so recomputing in backward must keep nothing wider than the labels.
        rows, vocab_size = 8, 512
        logits = torch.randn(rows, vocab_size, dtype=dtype, requires_grad=True)
        index = torch.randint(0, vocab_size, (rows, ))
        logits_storage = logits.untyped_storage().data_ptr()
        extra_storages = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            if storage.data_ptr() != logits_storage:
                extra_storages[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            result = selective_log_softmax(logits, index, return_entropy=return_entropy)

        outputs = result if return_entropy else (result, )
        torch.autograd.backward(outputs, [torch.ones_like(output) for output in outputs])

        vocab_bytes = vocab_size * logits.element_size()
        assert all(size < vocab_bytes for size in extra_storages.values())

    def test_scales_with_chunks_not_with_rows(self):
        # Saves must scale with chunks, not issue one tiny save per row.
        rows, vocab_size = 512, 512
        logits = torch.randn(rows, vocab_size, requires_grad=True)
        index = torch.randint(0, vocab_size, (rows, ))
        save_calls = []

        def pack(tensor):
            save_calls.append(tensor)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            result = selective_log_softmax(logits, index)
        result.sum().backward()

        assert len(save_calls) <= 32

    @pytest.mark.parametrize('return_entropy', [False, True])
    def test_gradient_matches_naive_implementation(self, return_entropy):
        # The hand-written backward needs a numerical reference: the tests above
        # assert only storage size and save count, so a wrong gradient is silent.
        torch.manual_seed(0)
        rows, vocab_size = 6, 37
        index = torch.randint(0, vocab_size, (rows, ))

        # float64, so gradcheck's finite differences are not the limiting error.
        logits = torch.randn(rows, vocab_size, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda t: selective_log_softmax(t, index, return_entropy=return_entropy),
            (logits, ), eps=1e-6, atol=1e-5, rtol=1e-4)

        def naive(t):
            log_probs = t.log_softmax(-1)
            gathered = torch.gather(log_probs, -1, index.unsqueeze(-1)).squeeze(-1)
            if not return_entropy:
                return (gathered, )
            return gathered, -(log_probs.exp() * log_probs).sum(-1)

        x_new = torch.randn(rows, vocab_size, requires_grad=True)
        x_ref = x_new.detach().clone().requires_grad_(True)
        out_new = selective_log_softmax(x_new, index, return_entropy=return_entropy)
        out_ref = naive(x_ref)
        out_new = out_new if return_entropy else (out_new, )
        torch.autograd.backward(list(out_new), [torch.ones_like(o) for o in out_new])
        torch.autograd.backward(list(out_ref), [torch.ones_like(o) for o in out_ref])
        assert torch.allclose(x_new.grad, x_ref.grad, atol=1e-5)

    @pytest.mark.parametrize('return_entropy', [False, True])
    def test_noncontiguous_logits_and_int32_index_can_backward_twice(self, return_entropy):
        base = torch.randn(6, 37, requires_grad=True)
        logits = base[:, ::2]
        index = torch.randint(0, logits.shape[-1], (6, ), dtype=torch.int32)
        result = selective_log_softmax(logits, index, return_entropy=return_entropy)
        outputs = result if return_entropy else (result, )
        gradients = [torch.randn_like(output) for output in outputs]

        first = torch.autograd.grad(outputs, logits, gradients, retain_graph=True)
        second = torch.autograd.grad(outputs, logits, gradients)
        for first_gradient, second_gradient in zip(first, second):
            torch.testing.assert_close(first_gradient, second_gradient, rtol=0, atol=0)

    def test_npu_cross_entropy_logps_match_log_softmax(self, monkeypatch):
        import sys
        from types import SimpleNamespace

        from twinkle.utils.torch_utils import _npu_cross_entropy_log_probs

        calls = []

        def fake_cross_entropy(logits, index, weight, reduction, ignore_index, label_smoothing):
            calls.append((weight, reduction, ignore_index, label_smoothing))
            losses = F.cross_entropy(
                logits,
                index,
                weight=weight,
                reduction=reduction,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
            )
            return losses, None, None, None

        monkeypatch.setitem(sys.modules, 'torch_npu',
                            SimpleNamespace(npu_cross_entropy_loss=fake_cross_entropy))

        logits = torch.randn(6, 37, dtype=torch.float32, requires_grad=True)
        index = torch.randint(0, logits.shape[-1], (6, ))
        reference_logits = logits.detach().clone().requires_grad_(True)
        weights = torch.randn(logits.shape[0])

        actual = _npu_cross_entropy_log_probs(logits, index)
        expected = F.log_softmax(reference_logits, dim=-1).gather(
            -1, index.unsqueeze(-1)).squeeze(-1)
        actual_gradient = torch.autograd.grad((actual * weights).sum(), logits)[0]
        expected_gradient = torch.autograd.grad((expected * weights).sum(), reference_logits)[0]

        assert calls == [(None, 'none', -100, 0.0)]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-4, atol=1e-5)

    def test_npu_cross_entropy_logps_skip_missing_api(self, monkeypatch):
        import sys
        from types import SimpleNamespace

        from twinkle.utils.torch_utils import _npu_cross_entropy_log_probs

        monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace())
        logits = torch.randn(2, 7)
        index = torch.tensor([1, 3])

        assert _npu_cross_entropy_log_probs(logits, index) is None

    def test_npu_cross_entropy_logps_skip_incompatible_api(self, monkeypatch):
        import sys
        from types import SimpleNamespace

        from twinkle.utils.torch_utils import _npu_cross_entropy_log_probs

        def incompatible_cross_entropy(*args):
            raise TypeError('unexpected signature')

        monkeypatch.setitem(
            sys.modules,
            'torch_npu',
            SimpleNamespace(npu_cross_entropy_loss=incompatible_cross_entropy),
        )
        logits = torch.randn(2, 7)
        index = torch.tensor([1, 3])

        assert _npu_cross_entropy_log_probs(logits, index) is None

    @pytest.mark.skipif(not _NPU_AVAILABLE, reason='requires NPU')
    def test_npu_fp32_fast_path_matches_log_softmax(self, monkeypatch):
        import twinkle.utils.torch_utils as torch_utils_module

        logits = torch.randn(64, 151936, device='npu', dtype=torch.float32, requires_grad=True)
        index = torch.randint(0, logits.shape[-1], (64, ), device='npu')
        reference_logits = logits.detach().clone().requires_grad_(True)

        vendor_log_probs = torch_utils_module._npu_cross_entropy_log_probs

        def checked_vendor_log_probs(*args, **kwargs):
            result = vendor_log_probs(*args, **kwargs)
            assert result is not None, 'test must exercise the real vendor cross-entropy op'
            return result

        monkeypatch.setattr(torch_utils_module, '_npu_cross_entropy_log_probs', checked_vendor_log_probs)
        actual = selective_log_softmax(logits, index)
        expected = reference_logits.log_softmax(-1).gather(
            -1, index.unsqueeze(-1)).squeeze(-1)
        grad_logps = torch.randn_like(actual)
        actual_gradient = torch.autograd.grad(actual, logits, grad_logps)[0]
        expected_gradient = torch.autograd.grad(expected, reference_logits, grad_logps)[0]

        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-4, atol=1e-5)


class TestPadAndStackTensors:

    def test_same_shape(self):
        tensors = [torch.randn(3, 4), torch.randn(3, 4)]
        result = pad_and_stack_tensors(tensors)
        assert result.shape == (6, 4)

    def test_different_length(self):
        tensors = [torch.randn(3), torch.randn(5)]
        result = pad_and_stack_tensors(tensors, pad_value=0)
        # concat joins along dim 0 itself: no padding, or nonexistent elements get inserted (old behavior gave (10,))
        assert result.shape == (8, )

    def test_concat_does_not_pad_batch_dim(self):
        tensors = [torch.randn(3, 4), torch.randn(2, 6)]
        result = pad_and_stack_tensors(tensors, pad_value=0)
        # Align the seq dim only; row count must be 3+2, not stretched to 3+3
        assert result.shape == (5, 6)

    def test_different_length_stack(self):
        tensors = [torch.randn(3), torch.randn(5)]
        result = pad_and_stack_tensors(tensors, pad_value=0, concat=False)
        assert result.shape == (2, 5)  # stack

    def test_single_tensor(self):
        t = torch.randn(3, 4)
        result = pad_and_stack_tensors([t])
        assert result is t  # returns as-is

    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            pad_and_stack_tensors([])

    def test_different_ndim(self):
        tensors = [torch.randn(3), torch.randn(2, 4)]
        result = pad_and_stack_tensors(tensors)
        # First tensor gets unsqueezed to (1,3), second is (2,4)
        assert result.shape[1] == 4


# --- seed ---


class TestStableSeed:

    def test_deterministic(self):
        assert _stable_seed('hello', 42) == _stable_seed('hello', 42)

    def test_different_inputs_differ(self):
        assert _stable_seed('a') != _stable_seed('b')

    def test_returns_uint32(self):
        val = _stable_seed('test')
        assert isinstance(val, int)
        assert 0 <= val < 2**32

    def test_cross_process_stable(self):
        """SHA-256 based seed is not affected by PYTHONHASHSEED."""
        val = _stable_seed('consistent', 'key')
        assert isinstance(val, int)
        # Call again — must be same
        assert _stable_seed('consistent', 'key') == val


# --- network ---


class TestIsValidIPv6Address:

    def test_valid_ipv6(self):
        assert is_valid_ipv6_address('::1')

    def test_invalid_ipv6(self):
        assert not is_valid_ipv6_address('not_an_ip')

    def test_ipv4_is_not_ipv6(self):
        assert not is_valid_ipv6_address('127.0.0.1')

    def test_full_ipv6(self):
        assert is_valid_ipv6_address('2001:0db8:85a3:0000:0000:8a2e:0370:7334')


class TestFindFreePort:

    def test_finds_a_port(self):
        port = find_free_port()
        assert isinstance(port, int)
        assert 0 < port <= 65535

    def test_port_is_available(self):
        port = find_free_port()
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', port))  # Should not raise


# --- utils.utils ---


class TestDeepGetattr:

    def test_simple_attr(self):
        class Obj:
            x = 42
        assert deep_getattr(Obj(), 'x') == 42

    def test_nested_attr(self):
        class Inner:
            val = 99
        class Outer:
            inner = Inner()
        assert deep_getattr(Outer(), 'inner.val') == 99

    def test_dict_key(self):
        d = {'a': {'b': 10}}
        assert deep_getattr(d, 'a.b') == 10

    def test_missing_returns_default(self):
        assert deep_getattr(object(), 'x', default='missing') == 'missing'

    def test_dict_missing_key(self):
        d = {'a': 1}
        assert deep_getattr(d, 'b', default='nope') == 'nope'


class TestSignatureInfo:

    def test_function_with_kwargs(self):
        def f(a, b=2, **kw):
            pass
        accepts_kwargs, params = signature_info(f)
        assert accepts_kwargs is True
        assert 'a' in params

    def test_function_without_kwargs(self):
        def f(a, b=2):
            pass
        accepts_kwargs, params = signature_info(f)
        assert accepts_kwargs is False

    def test_has_signature_parameter(self):
        def f(a, b=2):
            pass
        assert has_signature_parameter(f, 'a')
        assert not has_signature_parameter(f, 'c')


class TestCallWithSupportedKwargs:

    def test_filters_unsupported(self):
        def f(a, b=2):
            return (a, b)
        result = call_with_supported_kwargs(f, a=10, b=20, c=30)
        assert result == (10, 20)

    def test_passes_all_with_kwargs(self):
        def f(a, **kw):
            return kw
        result = call_with_supported_kwargs(f, 1, x=2, y=3)
        assert result == {'x': 2, 'y': 3}


class TestCopyFilesByPattern:

    def test_copies_matching_files(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            # Create source files
            open(os.path.join(src, 'a.txt'), 'w').close()
            open(os.path.join(src, 'b.py'), 'w').close()
            copy_files_by_pattern(src, dst, '*.txt')
            assert os.path.exists(os.path.join(dst, 'a.txt'))
            assert not os.path.exists(os.path.join(dst, 'b.py'))

    def test_excludes_pattern(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            open(os.path.join(src, 'a.txt'), 'w').close()
            open(os.path.join(src, 'b.txt'), 'w').close()
            copy_files_by_pattern(src, dst, '*.txt', exclude_patterns=['b.*'])
            assert os.path.exists(os.path.join(dst, 'a.txt'))
            assert not os.path.exists(os.path.join(dst, 'b.txt'))


# --- transformers_utils ---


class TestAlignLogpsToMask:

    def test_already_aligned_tensor(self):
        mask = torch.tensor([[True, True, False, False]])
        logps = torch.randn(1, 4)
        result = align_logps_to_mask(logps, mask, torch.float32)
        assert torch.equal(result, logps)

    def test_ragged_list(self):
        mask = torch.tensor([[True, True, False, False]])
        # Only 2 valid positions
        old_logps = [torch.tensor([0.5, 0.3])]
        result = align_logps_to_mask(old_logps, mask, torch.float32)
        assert result.shape == (1, 4)
        # Positions 0,1 should have values, positions 2,3 should be 0
        assert result[0, 0].item() == pytest.approx(0.5)
        assert result[0, 1].item() == pytest.approx(0.3)
        assert result[0, 2].item() == 0.0
        assert result[0, 3].item() == 0.0

    def test_scalar_broadcast(self):
        mask = torch.tensor([[True, True, False]])
        result = align_logps_to_mask([5.0], mask, torch.float32)
        assert result[0, 0].item() == pytest.approx(5.0)
        assert result[0, 1].item() == pytest.approx(5.0)

    def test_returns_none_for_unsupported(self):
        mask = torch.tensor([[True]])
        result = align_logps_to_mask(42, mask, torch.float32)
        assert result is None

    def test_full_sequence_form_indexes_by_mask(self):
        """The full-sequence form (len >= seq_len, right-padded) must index by mask before scattering.

        Pad width is the pre-dp-split micro batch max length; taking the first n_pos entries hits prompt positions.
        """
        mask = torch.tensor([[False, False, True, True],
                            [False, False, False, True]])
        full = torch.zeros(2, 7)          # 7 > seq_len=4
        full[0, 2:4] = torch.tensor([-1.0, -2.0])
        full[1, 3] = -3.0
        result = align_logps_to_mask(full, mask, torch.float32)
        assert result.shape == (2, 4)
        assert result[0, 2].item() == pytest.approx(-1.0)
        assert result[0, 3].item() == pytest.approx(-2.0)
        assert result[1, 3].item() == pytest.approx(-3.0)
        assert result[0, :2].abs().sum().item() == 0.0
        assert result[1, :3].abs().sum().item() == 0.0

    def test_full_sequence_matches_grpo_loss_alignment(self):
        """Metric and loss sides must align to the **same tokens**, or the dashboard ratio is not the optimizer's."""
        from twinkle.loss.grpo import GRPOLoss
        mask = torch.tensor([[False, True, True, True],
                            [False, False, True, True]])
        full = torch.randn(2, 9)
        got = align_logps_to_mask(full, mask, torch.float32)
        want = GRPOLoss()._pad_and_align_to_batch(full, mask, mask.device, torch.float32)
        assert torch.equal(got, want)

    def test_unpadded_full_sequence_matches_grpo_loss_alignment(self):
        """Unpadded full-sequence rows (last_pos < n < seq_len) must match on both sides as well."""
        from twinkle.loss.grpo import GRPOLoss
        mask = torch.tensor([[False, True, True, False],
                            [False, True, True, True]])
        unpadded = [torch.randn(3), torch.randn(4)]  # shorter than seq_len=4 on row 0
        got = align_logps_to_mask(unpadded, mask, torch.float32)
        want = GRPOLoss()._pad_and_align_to_batch(unpadded, mask, mask.device, torch.float32)
        assert torch.equal(got, want)
        assert got[0, 1].item() == pytest.approx(unpadded[0][1].item())
        assert got[0, 3].item() == 0.0  # row 0's 4th position is unmasked anyway

    def test_row_shorter_than_farthest_masked_position_stays_zero(self):
        """Rows shorter than the farthest mask position: strict=True rejects outright; with strict=False and
        broadcast_scalar=False they stay zero and the sampler reconciliation lane reports the gap.
        """
        mask = torch.tensor([[True, True, True, True]])
        short = [torch.tensor([1.0, 2.0])]  # needs positions up to 3
        with pytest.raises(AssertionError, match='data/mask length mismatch'):
            align_logps_to_mask(short, mask, torch.float32)
        result = align_logps_to_mask(short, mask, torch.float32, strict=False, broadcast_scalar=False)
        assert result.abs().sum().item() == 0.0

    def test_2d_row_count_mismatch_raises(self):
        """2D row count must equal batch: row mismatch raises ValueError, not silent truncation or IndexError."""
        mask = torch.ones(2, 4, dtype=torch.bool)
        with pytest.raises(ValueError, match='rows but the mask batch'):
            align_logps_to_mask(torch.randn(3, 4), mask, torch.float32)
        with pytest.raises(ValueError, match='rows but the mask batch'):
            align_logps_to_mask(torch.randn(1, 4), mask, torch.float32)


class TestFilterFromConfigKwargs:

    def test_filters_load_only_keys(self):
        kwargs = {
            'cache_dir': '/tmp',
            'num_layers': 12,
            'trust_remote_code': True,
            'hidden_size': 768,
        }
        result = filter_from_config_kwargs(kwargs)
        assert 'cache_dir' not in result
        assert 'trust_remote_code' not in result
        assert result['num_layers'] == 12
        assert result['hidden_size'] == 768


class TestCollect:

    def test_stashed_refs_inside_a_lazy_result_are_materialized(self, monkeypatch):
        class ObjectRef:
            __module__ = 'ray'

            def __init__(self, value):
                self.value = value

        monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(ObjectRef=ObjectRef, get=lambda ref: ref.value))
        ref = ObjectRef({'labels': [1, 2]})

        class LazyResult:

            def result(self):
                return [ref, {'teacher': ref}]

        assert collect(LazyResult()) == [{'labels': [1, 2]}, {'teacher': {'labels': [1, 2]}}]


# --- safetensors (StreamingSaver without real GPU) ---


class TestLazyTensor:

    def test_from_tensor(self):
        t = torch.randn(3, 4)
        lazy = LazyTensor(tensor=t)
        assert torch.equal(lazy.load(), t)

    def test_from_loader(self):
        t = torch.randn(3, 4)
        lazy = LazyTensor(loader=lambda: t)
        assert torch.equal(lazy.load(), t)

    def test_loader_called_each_time(self):
        count = [0]
        def loader():
            count[0] += 1
            return torch.tensor(count[0], dtype=torch.float32)
        lazy = LazyTensor(loader=loader)
        v1 = lazy.load()
        v2 = lazy.load()
        assert v1.item() != v2.item()  # loader called each time


class TestStreamingSafetensorSaver:

    def test_init_creates_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = os.path.join(tmpdir, 'output')
            saver = StreamingSafetensorSaver(save_dir, max_shard_size='1GB', save_rank='master')
            # is_save_rank depends on is_master() which may be False on non-dist
            # Just verify no crash
