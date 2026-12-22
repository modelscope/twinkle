# Copyright (c) ModelScope Contributors. All rights reserved.
"""Quantized weight refit: FP8/MXFP4 kernels, pre-flight guards, and requantize_checkpoint."""
import os

import json
import pytest
import torch
from safetensors.torch import load_file, save_file

from twinkle.sampler.vllm_sampler.quant_sync import fp8_kernel as FK
from twinkle.sampler.vllm_sampler.quant_sync import mxfp4_kernel as MX
from twinkle.sampler.vllm_sampler.quant_sync.checks import check_quantized_weight_sync

BLOCK = (16, 16)


@pytest.mark.parametrize('fail', [False, True])
@pytest.mark.parametrize('independent', [False, True])
def test_quant_sync_forwards_ipc_authentication_and_closes_reload(monkeypatch, fail, independent):
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    from twinkle.sampler.vllm_sampler.quant_sync.worker_extension import QuantSyncWorkerExtension

    worker = object.__new__(QuantSyncWorkerExtension)
    calls = []
    worker._open_quant_reload = lambda *args: True
    worker._close_quant_reload = lambda: calls.append('closed')

    def receive(self, **kwargs):
        calls.append(kwargs)
        if fail:
            raise RuntimeError('receive failed')

    monkeypatch.setattr(TwinkleWorkerExtension, 'update_weights_from_ipc', receive)
    if fail:
        with pytest.raises(RuntimeError, match='receive failed'):
            worker.update_weights_from_ipc(zmq_handle='ipc:///tmp/test.sock', auth_key='authenticated',
                                           independent=independent)
    else:
        worker.update_weights_from_ipc(zmq_handle='ipc:///tmp/test.sock', auth_key='authenticated',
                                       independent=independent)
    assert calls[0]['auth_key'] == 'authenticated'
    assert calls[0]['zmq_handle'] == 'ipc:///tmp/test.sock'
    assert calls[0]['independent'] is independent
    assert calls[-1] == 'closed'


class TestFP8Kernel:

    def test_constant_block_round_trips_exactly(self):
        """A constant 2.0 block quantizes to q*scale == 2.0 (the scale absorbs the magnitude)."""
        w = torch.full((16, 16), 2.0, dtype=torch.bfloat16)
        q, s = FK.scaled_fp8_blockwise(w, BLOCK)
        assert q.dtype == torch.float8_e4m3fn
        assert float(q[0, 0]) == FK.FP8_MAX  # the max element rides at FP8_MAX
        assert float(q[0, 0]) * float(s[0, 0]) == pytest.approx(2.0, rel=1e-3)

    def test_saturation_is_lossless_for_the_block_max(self):
        """A block of 1792 saturates the fp8 value but the per-block scale carries it exactly."""
        w = torch.full((16, 16), 4 * FK.FP8_MAX, dtype=torch.bfloat16)
        q, s = FK.scaled_fp8_blockwise(w, BLOCK)
        assert float(q[0, 0]) * float(s[0, 0]) == pytest.approx(1792.0, rel=1e-3)

    def test_triton_and_pytorch_paths_agree(self):
        """The PyTorch fallback (_DISABLE_TRITON_FP8) must produce the same bytes and scales as triton."""
        x = torch.randn(64, 64, dtype=torch.bfloat16)
        q_t, s_t = FK.scaled_fp8_blockwise(x, BLOCK)
        FK._DISABLE_TRITON_FP8 = True
        try:
            q_p, s_p = FK.scaled_fp8_blockwise(x, BLOCK)
        finally:
            FK._DISABLE_TRITON_FP8 = False
        assert torch.equal(q_t, q_p)
        assert torch.allclose(s_t, s_p)

    def test_per_tensor_scale_is_one_per_logical_width(self):
        """A per-tensor FP8 engine holds one scale per logical matrix; widths must tile the rows."""
        weight = torch.zeros(4, 8, dtype=torch.bfloat16)
        weight[:3] = torch.randn(3, 8) * 0.01
        weight[3:] = 1000.0
        q, s = FK.scaled_fp8_per_tensor(weight, [3, 1])
        assert q.dtype == torch.float8_e4m3fn and q.shape == weight.shape and s.shape == (2,)
        assert float(s[1]) == pytest.approx(1000.0 / FK.FP8_MAX, rel=1e-5)
        assert float(q[:3].float().abs().max()) == pytest.approx(FK.FP8_MAX, rel=1e-2)
        whole, _ = FK.scaled_fp8_per_tensor(weight)
        assert float(whole[:3].float().abs().max()) < 8.0  # 0.01 / (1000/448): the small band is lost

        zeros, unit = FK.scaled_fp8_per_tensor(torch.zeros(2, 2, dtype=torch.bfloat16))
        assert float(unit[0]) == 1.0 and not zeros.float().isnan().any()
        with pytest.raises(RuntimeError, match='do not tile'):
            FK.scaled_fp8_per_tensor(weight, [3, 2])

    def test_ceil_div(self):
        """Block-count ceiling for non-multiple sizes."""
        assert FK.ceil_div(7, 3) == 3
        assert FK.ceil_div(6, 3) == 2

    def test_fp8_constants(self):
        """The e4m3 value range."""
        assert FK.FP8_DTYPE == torch.float8_e4m3fn
        assert FK.FP8_MAX == 448.0 and FK.FP8_MIN == -448.0


class TestMXFP4Kernel:

    def test_packing_two_nibbles_per_byte(self):
        """[R, 32] bf16 packs to [R, 16] int8 (two E2M1 nibbles per byte) with a per-row scale."""
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        scale = torch.ones(4, 1, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(x, scale)
        assert packed.shape == (4, 16) and packed.dtype == torch.int8
        assert out_scale.shape == (4, 1)
        assert MX.MXFP4_BLOCK_SIZE == 32

    def test_dequantized_values_land_on_the_e2m1_grid(self):
        """Dequantized / scale lands exactly on the E2M1 grid; the output scale is recomputed
        per block as a power of two, so the oracle normalizes by it first."""
        x = torch.randn(8, 32, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(x, torch.ones(8, 1, dtype=torch.bfloat16))
        deq = MX.dequantize_mxfp4_e2m1(packed, out_scale).float()
        normalized = deq / out_scale.float()
        grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        for value in normalized.abs().flatten().tolist():
            assert min(abs(value - g) for g in grid) < 1e-3, f'{value} is off the E2M1 grid'

    def test_output_scale_is_a_power_of_two(self):
        """ue8m0 scales only hold exact powers of two, so the kernel rounds the block scale up to one."""
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        _, out_scale = MX.quantize_mxfp4_e2m1(x, torch.ones(4, 1, dtype=torch.bfloat16))
        exponents = torch.log2(out_scale.float()).flatten().tolist()
        for e in exponents:
            assert abs(e - round(e)) < 1e-3, f'scale exponent {e} is not integral'

    def test_constant_block_hand_computed_oracle(self):
        """Hand-computed oracle: a constant 0.9 block gives scale 0.25 and code 6 per element
        (each byte 0x66), dequantizing to exactly 1.0."""
        x = torch.full((1, 32), 0.9, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(x, torch.ones(1, 1, dtype=torch.bfloat16))
        assert packed.view(torch.uint8).tolist() == [[0x66] * 16]
        assert out_scale.item() == 0.25
        assert MX.dequantize_mxfp4_e2m1(packed, out_scale).unique().tolist() == [1.0]

    def test_geometry_guards(self):
        """An odd column count or a mis-shaped scale is rejected with the geometry named."""
        with pytest.raises(RuntimeError, match='geometry'):
            MX.quantize_mxfp4_e2m1(torch.randn(2, 31, dtype=torch.bfloat16),
                                   torch.ones(2, 1, dtype=torch.bfloat16))
        with pytest.raises(RuntimeError, match='geometry'):
            MX.quantize_mxfp4_e2m1(torch.randn(4, 32, dtype=torch.bfloat16),
                                   torch.ones(3, 1, dtype=torch.bfloat16))


class _Cfg:

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _vllm():
    return _Cfg(rollout_sampler='vllm')


class TestCheckQuantizedWeightSync:
    """Pre-flight guards: safe to call unconditionally, refusing combinations the refit cannot serve."""

    def test_non_vllm_backend_is_noop(self):
        check_quantized_weight_sync(_Cfg(model_type='deepseek_v4'), None,
                                    _Cfg(tuner='full'), _Cfg(rollout_sampler='sglang'))

    def test_non_deepseek_model_is_noop(self):
        check_quantized_weight_sync(_Cfg(model_type='qwen2'), None,
                                    _Cfg(tuner='full'), _vllm())

    def test_fp4_experts_with_sleep_level_2_rejected(self):
        """sleep_level=2 discards the rollout engine's parameters; the MXFP4 experts would wake as
        uninitialized memory and the rollout would emit garbage from the first token."""
        with pytest.raises(NotImplementedError, match='sleep_level=2'):
            check_quantized_weight_sync(_Cfg(model_type='deepseek_v4', expert_dtype='fp4'), None,
                                        _Cfg(tuner='full'), _Cfg(rollout_sampler='vllm', sleep_level=2))

    def test_sleep_level_1_is_fine(self):
        check_quantized_weight_sync(_Cfg(model_type='deepseek_v4', expert_dtype='fp4'), None,
                                    _Cfg(tuner='full'), _Cfg(rollout_sampler='vllm', sleep_level=1))

    def test_lora_on_routed_experts_of_quantized_engine_rejected(self):
        """A merged LoRA delta is far below the MXFP4 grid step -- re-packing would replace the
        adapter update with quantization noise."""
        hf = _Cfg(model_type='deepseek_v4',
                  quantization_config=_Cfg(quant_method='mxfp4'))
        with pytest.raises(NotImplementedError, match='routed experts'):
            check_quantized_weight_sync(hf, None, _Cfg(tuner='lora', target_modules=['all-linear']),
                                        _vllm())

    def test_lora_off_the_experts_is_fine(self):
        hf = _Cfg(model_type='deepseek_v4',
                  quantization_config=_Cfg(quant_method='mxfp4'))
        check_quantized_weight_sync(hf, None, _Cfg(tuner='lora', target_modules=['o_proj']), _vllm())

    def test_full_precision_engine_with_expert_lora_is_fine(self):
        """A BF16 engine loads the adapter stream as-is -- an adapter on the experts is fine there."""
        check_quantized_weight_sync(_Cfg(model_type='deepseek_v4'), None,
                                    _Cfg(tuner='lora', target_modules=['all-linear']), _vllm())


class TestRequantizeCheckpoint:
    """Rewrite a real on-disk BF16 export back into the source's packed format."""

    def _write(self, root, tensors, expert_dtype='fp4'):
        os.makedirs(root, exist_ok=True)
        save_file(tensors, os.path.join(root, 'model.safetensors'))
        with open(os.path.join(root, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump({'expert_dtype': expert_dtype}, f)

    def test_bf16_export_repacks_to_source_format(self, tmp_path):
        key = 'model.ffn.experts.0.weight'
        w = torch.randn(4, 32, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(w, torch.ones(4, 1, dtype=torch.bfloat16))
        src = tmp_path / 'src'
        self._write(str(src), {key: packed, key.replace('.weight', '.scale'): out_scale})
        ckpt = tmp_path / 'ckpt'
        self._write(str(ckpt), {key: w})

        counts = requantize_checkpoint(str(ckpt), str(src))
        assert counts['mxfp4'] == 1 and counts['fp8'] == 0 and counts['kept'] == 0

        # read back from the WRITTEN artifact: the bf16 export became the packed form, byte-equal
        # to packing the same bf16 weights directly.
        re = load_file(str(ckpt / 'model.safetensors'))
        assert sorted(re) == sorted([key, key.replace('.weight', '.scale')])
        assert torch.equal(re[key], packed)
        assert torch.equal(re[key.replace('.weight', '.scale')], out_scale)

    def test_non_packed_source_returns_none(self, tmp_path):
        plain = tmp_path / 'plain'
        self._write(str(plain), {'a.weight': torch.randn(2, 2)})
        ckpt = tmp_path / 'ckpt'
        self._write(str(ckpt), {'a.weight': torch.randn(2, 2)})
        assert requantize_checkpoint(str(ckpt), str(plain)) is None


def requantize_checkpoint(*args, **kwargs):
    from twinkle.sampler.vllm_sampler.quant_sync.requantize import requantize_checkpoint as fn

    return fn(*args, **kwargs)


class TestIsQuantizedSyncModel:
    """Whether weight sync into this engine has to go through quantization."""

    def test_none_config_is_not_quantized(self):
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        assert is_quantized_sync_model(None) is False

    def test_deepseek_v4_hf_config_forces_quantized(self):
        """The MXFP4 refit is keyed off model_type, not just an Fp8Config."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        cfg = _Cfg(quant_config=None,
                   model_config=_Cfg(hf_config=_Cfg(model_type='deepseek_v4')))
        assert is_quantized_sync_model(cfg) is True

    def test_plain_model_is_not_quantized(self):
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        cfg = _Cfg(quant_config=None,
                   model_config=_Cfg(hf_config=_Cfg(model_type='qwen2')))
        assert is_quantized_sync_model(cfg) is False

    def test_deepseek_v41_requires_declared_quantization(self):
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        bf16 = _Cfg(quant_config=None,
                    model_config=_Cfg(hf_config=_Cfg(model_type='deepseek_v41')))
        assert is_quantized_sync_model(bf16) is False

        quantized = _Cfg(quant_config=None,
                         model_config=_Cfg(hf_config=_Cfg(
                             model_type='deepseek_v41',
                             quantization_config=_Cfg(quant_method='fp8'))))
        assert is_quantized_sync_model(quantized) is True

        text_quantized = _Cfg(quant_config=None,
                              model_config=_Cfg(hf_config=_Cfg(
                                  model_type='deepseek_v41',
                                  text_config=_Cfg(model_type='deepseek_v41_text',
                                                   quantization_config=_Cfg(quant_method='fp8')))))
        assert is_quantized_sync_model(text_quantized) is True


def test_apply_unpinned_sleep_backup_patch_is_gated_to_quantized_engines(monkeypatch):
    from twinkle.sampler.vllm_sampler.quant_sync import manager as M

    calls = []
    monkeypatch.setattr(M, '_apply_unpinned_sleep_backup_patch', lambda: calls.append(True))
    monkeypatch.setattr(M._quant_state, 'vllm_patches', [object()])
    M.apply_vllm_quant_patches(
        _Cfg(quant_config=None, model_config=_Cfg(hf_config=_Cfg(model_type='qwen2'))))
    assert calls == []
    M.apply_vllm_quant_patches(
        _Cfg(quant_config=None, model_config=_Cfg(hf_config=_Cfg(model_type='deepseek_v4'))))
    assert calls == [True]


def test_strip_adapter_weights_drops_dora_magnitude():
    from twinkle.sampler.vllm_sampler.quant_sync.worker_extension import _strip_adapter_weights

    weights = [
        ('a.lora_A.weight', 1),
        ('a.lora_B.weight', 2),
        ('a.lora_embedding.weight', 3),
        ('a.lora_magnitude_vector', 4),
        ('a.weight', 5),
    ]
    assert _strip_adapter_weights(weights) == [('a.weight', 5)]


def test_refit_probe_replays_remaining_after_moe_expert_dispatch():
    from twinkle.sampler.vllm_sampler.vllm_worker_extension import TwinkleWorkerExtension

    worker = object.__new__(TwinkleWorkerExtension)

    class _Model:

        def load_weights(self, weights):
            raise RuntimeError('reject')

    worker.model_runner = _Cfg(model=_Model())
    worker._load_lora_wrapped_moe_experts = lambda weights: weights[1:]
    probed = []
    worker._probe_weight_load = lambda weights: probed.append(weights)
    expert = ('experts.w', torch.zeros(1))
    dense = ('dense.w', torch.ones(1))
    with pytest.raises(RuntimeError, match='reject'):
        worker._load_weights([expert, dense], None, False)
    assert probed == [[dense]]


class _Experts(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float8_e4m3fn),
                                             requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float8_e4m3fn),
                                            requires_grad=False)


class _MoERunner(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.routed_experts = _Experts()


class _Layer(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.mlp = _MoERunner()


class _MoEModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer()])


class TestParamNameResolution:
    """HF name -> vLLM module resolution via the model's mapper and the reverse packed-modules mapping."""

    def test_walk_stops_at_the_fused_moe_block(self):
        """Traversal stops at the fused-MoE block: the expert index is not a real submodule
        (vLLM's fused weight loader consumes it)."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import _walk_to_module

        model = _MoEModel()
        for name in ('layers.0.mlp.experts.3.w1.weight', 'layers.0.mlp.experts.7.w2.weight'):
            assert _walk_to_module(model, name) is model.layers[0].mlp.routed_experts

    def test_expert_module_duck_typing(self):
        """Expert-weight modules are recognized by concrete classes when importable, else by
        w13_weight/w2_weight duck typing."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import _is_expert_weight_module, _is_fused_moe_block

        model = _MoEModel()
        experts, runner = model.layers[0].mlp.routed_experts, model.layers[0].mlp
        assert _is_expert_weight_module(experts)
        assert _is_fused_moe_block(runner)  # MoERunner: stops via routed_experts
        assert _is_fused_moe_block(experts)  # pre-0.24 FusedMoE shape: stops too
        assert not _is_expert_weight_module(torch.nn.Linear(2, 2))

    def test_packed_module_name_is_reversed(self):
        """``q_proj`` lives on ``qkv_proj`` in vLLM: the walk reaches it through the reverse
        of packed_modules_mapping."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import _walk_to_module

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.qkv_proj = torch.nn.Linear(2, 2)

        _Model.packed_modules_mapping = {'qkv_proj': ['q_proj', 'k_proj', 'v_proj']}
        model = _Model()
        assert _walk_to_module(model, 'q_proj.weight') is model.qkv_proj

    def test_unresolvable_name_raises_key_error(self):
        """An unresolvable name must raise, not silently stream BF16 into a staged FP8 parameter."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import get_module_from_param_name

        with pytest.raises(KeyError, match='Refusing to guess'):
            get_module_from_param_name(_MoEModel(), 'layers.0.nothere.weight')

    def test_mapper_none_and_exception_fall_back(self):
        """No mapper passes the name through; a raising mapper falls back to the raw name;
        a mapper dropping the name resolves to None."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import _to_vllm_param_name, get_module_from_param_name

        class _Mapper:

            def _map_name(self, name):
                return None if 'drop' in name else name.replace('head.', 'lm_head.')

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.lm_head = torch.nn.Linear(2, 2)

        _Model.hf_to_vllm_mapper = _Mapper()
        model = _Model()
        assert _to_vllm_param_name(model, 'head.weight') == 'lm_head.weight'
        assert get_module_from_param_name(model, 'model.drop.weight') is None

        class _BadMapper:

            def _map_name(self, name):
                raise RuntimeError('boom')

        _Model.hf_to_vllm_mapper = _BadMapper()
        assert _to_vllm_param_name(model, 'fc.weight') == 'fc.weight'

        class _Plain(torch.nn.Module):
            pass

        assert _to_vllm_param_name(_Plain(), 'x.weight') == 'x.weight'


class TestIsFp8Weight:
    """FP8 candidacy from the owning module's parameter dtype, with a leaf-name pre-screen and cache."""

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        from twinkle.sampler.vllm_sampler.quant_sync import manager as M

        M._quant_state.seen_params.clear()
        M._quant_state.fp8_param_names.clear()
        yield
        M._quant_state.seen_params.clear()
        M._quant_state.fp8_param_names.clear()

    @staticmethod
    def _model_with(dtype):
        pytest.importorskip('vllm')
        from vllm.model_executor.layers.linear import LinearBase

        class _Fake(LinearBase):
            pass

        linear = object.__new__(_Fake)  # skip __init__: only the dtype is under test
        linear.weight = torch.zeros(2, 2, dtype=dtype)

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.fc = linear

        return _Model()

    def test_fp8_linear_is_candidate_and_cached(self):
        from twinkle.sampler.vllm_sampler.quant_sync import manager as M

        model = self._model_with(torch.float8_e4m3fn)
        assert M.is_fp8_weight('fc.weight', model) is True
        assert 'fc.weight' in M._quant_state.fp8_param_names

    def test_quant_stream_follows_the_engine_scale_layout(self):
        """A per-tensor engine (weight_block_size=None) gets weight + weight_scale (one entry per
        logical width); a block engine gets weight + weight_scale_inv of block-grid shape."""
        from types import SimpleNamespace

        from twinkle.sampler.vllm_sampler.quant_sync import manager as M

        model = self._model_with(torch.float8_e4m3fn)
        model.fc.logical_widths = [2, 1]
        weight = torch.randn(3, 4)
        stream = dict(M.quant_weights([('fc.weight', weight)], model, SimpleNamespace(weight_block_size=None)))
        assert set(stream) == {'fc.weight', 'fc.weight_scale'}
        assert stream['fc.weight'].shape == (3, 4) and stream['fc.weight_scale'].shape == (2,)
        block = dict(M.quant_weights([('fc.weight', weight)], model, SimpleNamespace(weight_block_size=(2, 2))))
        assert set(block) == {'fc.weight', 'fc.weight_scale_inv'}
        assert block['fc.weight_scale_inv'].shape == (2, 2)

        # A packed component resolving onto a fused module must tile the component's OWN rows and
        # emit ONE scalar scale; passing module.logical_widths verbatim trips the kernel's rows guard.
        class _ShardMapper:

            def _map_name_with_shard(self, key):
                if '.in_proj_qkv' in key:
                    return key.replace('.in_proj_qkv', '.in_proj_qkvz', 1), (0, 1, 2)
                if '.in_proj_z' in key:
                    return key.replace('.in_proj_z', '.in_proj_qkvz', 1), 3
                return key, None

            def _map_name(self, key):
                result = self._map_name_with_shard(key)
                return result[0] if result is not None else None

        fused = self._model_with(torch.float8_e4m3fn)
        holder = torch.nn.Module()
        holder.in_proj_qkvz = fused.fc
        fused.linear_attn = holder
        fused.linear_attn.in_proj_qkvz.logical_widths = [2048, 2048, 4096, 4096]
        fused.hf_to_vllm_mapper = _ShardMapper()
        qkv = torch.randn(8192, 8)
        shard = dict(M.quant_weights([('linear_attn.in_proj_qkv.weight', qkv)], fused,
                                     SimpleNamespace(weight_block_size=None)))
        assert shard['linear_attn.in_proj_qkv.weight'].shape == (8192, 8)
        assert shard['linear_attn.in_proj_qkv.weight_scale'].shape == (1,)
        z = torch.randn(4096, 8)
        single = dict(M.quant_weights([('linear_attn.in_proj_z.weight', z)], fused,
                                      SimpleNamespace(weight_block_size=None)))
        assert single['linear_attn.in_proj_z.weight'].shape == (4096, 8)
        assert single['linear_attn.in_proj_z.weight_scale'].shape == (1,)

    def test_per_tensor_shard_widths_use_nested_stacked_mappers(self):
        """Stacked shard metadata may live on a NESTED module's mapper (target or drafter side),
        not the owner's own; resolution must scan nested mappers and the packed fallback."""
        from types import SimpleNamespace

        from vllm.model_executor.models.utils import WeightsMapper

        from twinkle.sampler.vllm_sampler.quant_sync import manager as M

        stacked = WeightsMapper(orig_to_new_stacked={
            '.in_proj_qkv': ('.in_proj_qkvz', (0, 1, 2)),
            '.in_proj_z': ('.in_proj_qkvz', 3),
        })
        prefix_only = WeightsMapper(orig_to_new_prefix={'model.language_model.': 'language_model.model.'})
        packed = {'in_proj_qkvz': ['in_proj_qkv', 'in_proj_z'], 'qkv_proj': ['q_proj', 'k_proj', 'v_proj']}

        def _target(with_nested_mapper):
            fused = self._model_with(torch.float8_e4m3fn)
            fused.fc.logical_widths = [2048, 2048, 4096, 4096]
            holder = torch.nn.Module()
            holder.in_proj_qkvz = fused.fc
            layer = torch.nn.Module()
            layer.linear_attn = holder
            inner = torch.nn.Module()
            inner.layers = torch.nn.ModuleList([layer])
            if with_nested_mapper:
                inner.hf_to_vllm_mapper = stacked
            lang = torch.nn.Module()
            lang.model = inner
            fused.language_model = lang
            fused.hf_to_vllm_mapper = prefix_only
            fused.packed_modules_mapping = packed
            return fused

        def _drafter():
            # Qwen3_5MTP shape: no own mapper, the nested predictor carries it.
            pred = torch.nn.Module()
            pred.hf_to_vllm_mapper = stacked
            draft = torch.nn.Module()
            draft.model = pred
            draft.packed_modules_mapping = packed
            return draft

        cfg = SimpleNamespace(weight_block_size=None)
        qkv_name = 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
        z_name = 'model.language_model.layers.0.linear_attn.in_proj_z.weight'
        # Nested mapper on the TARGET side.
        stream = dict(M.quant_weights([(qkv_name, torch.randn(8192, 8))], _target(True), cfg))
        assert stream[qkv_name + '_scale'].shape == (1,)
        # Nested mapper only on the DRAFTER side (target's nested module has none).
        stream = dict(M.quant_weights([(qkv_name, torch.randn(8192, 8))], _target(False), cfg, drafter=_drafter()))
        assert stream[qkv_name + '_scale'].shape == (1,)
        stream = dict(M.quant_weights([(z_name, torch.randn(4096, 8))], _target(True), cfg))
        assert stream[z_name + '_scale'].shape == (1,)
        # A fused-on-disk name substring-matches the stacked entry but spans the WHOLE pack:
        # the rows guard must keep the full widths (one scale per logical matrix).
        fused_name = 'model.language_model.layers.0.linear_attn.in_proj_qkvz.weight'
        stream = dict(M.quant_weights([(fused_name, torch.randn(12288, 8))], _target(True), cfg))
        assert stream[fused_name + '_scale'].shape == (4,)

    def test_per_tensor_packed_fallback_strips_the_weight_leaf(self):
        """With no stacked mapper, the packed-position fallback matches the MODULE component
        ('q_proj'), not the trailing parameter leaf ('weight')."""
        from types import SimpleNamespace

        from twinkle.sampler.vllm_sampler.quant_sync import manager as M

        fused = self._model_with(torch.float8_e4m3fn)
        fused.fc.logical_widths = [4, 2, 2]
        holder = torch.nn.Module()
        holder.qkv_proj = fused.fc
        fused.attn = holder
        fused.packed_modules_mapping = {'qkv_proj': ['q_proj', 'k_proj', 'v_proj']}
        stream = dict(M.quant_weights([('attn.q_proj.weight', torch.randn(4, 3))], fused,
                                      SimpleNamespace(weight_block_size=None)))
        assert stream['attn.q_proj.weight_scale'].shape == (1,)
        stream = dict(M.quant_weights([('attn.k_proj.weight', torch.randn(2, 3))], fused,
                                      SimpleNamespace(weight_block_size=None)))
        assert stream['attn.k_proj.weight_scale'].shape == (1,)

    def test_bf16_linear_is_not(self):
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_fp8_weight

        assert is_fp8_weight('fc.weight', self._model_with(torch.bfloat16)) is False

    def test_bias_leaf_is_prescreened_out(self):
        """The cheap pre-screen answers without any module walk: only weight leaves and the
        packed gate_up_proj/down_proj names can be FP8."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_fp8_weight

        model = self._model_with(torch.float8_e4m3fn)
        assert is_fp8_weight('fc.bias', model) is False
        assert is_fp8_weight('fc.weight_scale_inv', model) is False

    def test_packed_projection_leaf_passes_the_prescreen(self):
        """A packed fused-MoE projection leaf (no .weight suffix) is not prescreened out; it
        walks to its module and the dtype decides (a bf16 module answers False)."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_fp8_weight

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.mlp = torch.nn.Linear(2, 2, dtype=torch.bfloat16)

        assert is_fp8_weight('mlp.gate_up_proj', _Model()) is False


class TestOnlineFp8Refit:
    """vLLM's ONLINE fp8 methods (quantization/online/fp8.py) must be patched too: staging,
    the re-process round-trip, and checkpoint-dtype streaming for online layers."""

    def test_patcher_list_covers_online_methods(self):
        pytest.importorskip('vllm')
        from twinkle.sampler.vllm_sampler.quant_sync import vllm_fp8 as VF

        import vllm.model_executor.layers.quantization.online.fp8 as online_fp8
        from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
        patchers = VF.build_fp8_method_patchers(True)
        classes = [Fp8LinearMethod]
        for cls_name in (
                'Fp8PerTensorOnlineLinearMethod',
                'Fp8PerBlockOnlineLinearMethod',
                'Fp8PtpcOnlineLinearMethod',
                'Fp8PerTensorOnlineMoEMethod',
                'Fp8PerBlockOnlineMoEMethod',
                'Fp8PtpcOnlineMoEMethod',
        ):
            cls = getattr(online_fp8, cls_name, None)
            if cls is not None:
                classes.append(cls)
        for patcher in patchers:
            patcher.start()
        try:
            # Every online class's hook must actually be the refit wrapper, not just listed.
            for cls in classes:
                assert cls.process_weights_after_loading.__name__ == '_patched_process_weights_after_loading', cls
        finally:
            for patcher in reversed(patchers):
                patcher.stop()

    def test_online_layer_stages_and_refolds_checkpoint_layout(self):
        """CPU round-trip with an online-style method: guard flag, quantize ignoring any loaded
        scale, transpose, scale registered only at post-load; replace_parameter goes through the
        real online module namespace. The CUDA quant kernel has no CPU backend, so twinkle's own
        CPU-capable per-tensor kernel supplies the numeric step."""
        pytest.importorskip('vllm')
        from types import SimpleNamespace

        import vllm.model_executor.layers.quantization.online.fp8 as online_fp8
        from twinkle.sampler.vllm_sampler.quant_sync import vllm_fp8 as VF

        def online_style_process(self, layer):
            if getattr(layer, '_already_called_process_weights_after_loading', False):
                return
            q, s = FK.scaled_fp8_per_tensor(layer.weight, [layer.weight.shape[0]])
            online_fp8.replace_parameter(layer, 'weight', q.t().data)
            online_fp8.replace_parameter(layer, 'weight_scale', s.data)
            layer._already_called_process_weights_after_loading = True

        layer = torch.nn.Module()
        weight = torch.nn.Parameter(torch.randn(6, 4, dtype=torch.bfloat16), requires_grad=False)
        weight.output_dim = 0
        layer.register_parameter('weight', weight)
        wrapped = VF._make_process_weights_after_loading_wrapper(
            online_style_process, ('vllm.model_executor.layers.quantization.online.fp8',))
        # The refit re-process dispatches through layer.quant_method, like the real engine.
        layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda lyr: wrapped(None, lyr))
        wrapped(None, layer)

        # Initial load: inference layout is transposed fp8 + a scalar scale that only exists now.
        assert layer.weight.dtype == torch.float8_e4m3fn and layer.weight.shape == (4, 6)
        assert layer.weight_scale.shape == (1,)
        assert layer._already_called_process_weights_after_loading is True
        pristine = getattr(layer, VF._FP8_PRISTINE_ATTR)
        assert pristine['weight'] == ((6, 4), torch.bfloat16)
        assert pristine['weight_scale'] == ((1,), torch.float32)
        # Loader metadata survived the rebuild (the refit dispatches on it).
        assert layer.weight.output_dim == 0
        live_weight_ptr = layer.weight.data_ptr()
        live_scale_ptr = layer.weight_scale.data_ptr()

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.fc = layer

        model = _Model()
        staged = VF.stage_fp8_params_for_loading(model)
        assert staged == [layer]
        assert layer.weight.dtype == torch.bfloat16 and layer.weight.shape == (6, 4)

        # The synced stream writes checkpoint-dtype values into the staged buffer.
        synced = torch.randn(6, 4, dtype=torch.bfloat16)
        layer.weight.data.copy_(synced)
        VF.process_fp8_weights_after_loading(staged, model=model, loaded_params={'fc.weight'})

        # Re-derived inference layout folded into the ORIGINAL storage (CUDA-graph safe).
        assert layer.weight.dtype == torch.float8_e4m3fn and layer.weight.shape == (4, 6)
        assert layer.weight.data_ptr() == live_weight_ptr
        assert layer.weight_scale.data_ptr() == live_scale_ptr
        dequant = layer.weight.to(torch.float32) * layer.weight_scale.to(torch.float32)
        assert torch.allclose(dequant, synced.t().to(torch.float32), atol=0.25, rtol=0.1)
        assert not hasattr(layer, VF._FP8_LIVE_ATTR)

    def test_quant_weights_streams_checkpoint_dtype_for_online_layers(self):
        """Online layers must not be pre-quantized on the sender: their post-load hook derives
        weight and scale from the staged buffer and ignores any loaded scale, so streaming fp8
        codes would be quantized twice."""
        from types import SimpleNamespace

        from twinkle.sampler.vllm_sampler.quant_sync import manager as M

        pytest.importorskip('vllm')
        from vllm.model_executor.layers.linear import LinearBase

        class _Fake(LinearBase):
            pass

        linear = object.__new__(_Fake)
        linear.weight = torch.zeros(6, 4, dtype=torch.float8_e4m3fn)
        linear.logical_widths = [6]
        linear.quant_method = SimpleNamespace(uses_meta_device=True)

        class _Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.fc = linear

        model = _Model()
        M._quant_state.seen_params.clear()
        M._quant_state.fp8_param_names.clear()
        weight = torch.randn(6, 4, dtype=torch.bfloat16)
        stream = dict(M.quant_weights([('fc.weight', weight)], model, SimpleNamespace(weight_block_size=None)))
        assert set(stream) == {'fc.weight'}
        assert stream['fc.weight'].dtype == torch.bfloat16
        assert torch.equal(stream['fc.weight'], weight)

        # An offline (checkpoint-serialized) method keeps the existing quantized emission.
        linear.quant_method = SimpleNamespace(uses_meta_device=False)
        M._quant_state.seen_params.clear()
        M._quant_state.fp8_param_names.clear()
        stream = dict(M.quant_weights([('fc.weight', weight)], model, SimpleNamespace(weight_block_size=None)))
        assert set(stream) == {'fc.weight', 'fc.weight_scale'}
        assert stream['fc.weight'].dtype == torch.float8_e4m3fn
        M._quant_state.seen_params.clear()
        M._quant_state.fp8_param_names.clear()
