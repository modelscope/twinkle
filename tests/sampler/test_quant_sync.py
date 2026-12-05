# Copyright (c) ModelScope Contributors. All rights reserved.
"""Quantized weight refit — kernels + pre-flight guards + re-quantization (L1).

The quantization-aware rollout refit's numeric half: the blockwise BF16->FP8 kernel (triton and its
PyTorch fallback must agree bit-for-bit), the MXFP4 E2M1 packer (two nibbles per int8 byte, the
dequantized grid landing exactly on the E2M1 value set), the pre-flight guards refusing the
engine/training combinations the refit cannot serve, and ``requantize_checkpoint`` rewriting a real
on-disk BF16 export back into the source's packed format (read back from the written artifact).

The vLLM refit itself needs a live quantized engine and checkpoint -- environment-gated,
not covered here.
"""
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
        """S19-01: a constant 2.0 block quantizes to q*scale == 2.0 (the scale absorbs the
        magnitude, the fp8 value rides at the top of its range)."""
        w = torch.full((16, 16), 2.0, dtype=torch.bfloat16)
        q, s = FK.scaled_fp8_blockwise(w, BLOCK)
        assert q.dtype == torch.float8_e4m3fn
        assert float(q[0, 0]) == FK.FP8_MAX  # the max element rides at FP8_MAX
        assert float(q[0, 0]) * float(s[0, 0]) == pytest.approx(2.0, rel=1e-3)

    def test_saturation_is_lossless_for_the_block_max(self):
        """S19-03: a block of 1792 (= 4*448) saturates the fp8 value but the per-block scale
        carries it -- dequantize gives back exactly 1792."""
        w = torch.full((16, 16), 4 * FK.FP8_MAX, dtype=torch.bfloat16)
        q, s = FK.scaled_fp8_blockwise(w, BLOCK)
        assert float(q[0, 0]) * float(s[0, 0]) == pytest.approx(1792.0, rel=1e-3)

    def test_triton_and_pytorch_paths_agree(self):
        """S19-01/06: forcing the PyTorch fallback (_DISABLE_TRITON_FP8) must produce the SAME
        quantized bytes and scales as the triton path -- a silent divergence would make the refit
        non-deterministic across machines."""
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
        """P19: a per-tensor FP8 engine holds one scale per logical matrix. PLAN (case | input |
        expected | failure it kills): fused | widths [3, 1] over bands of different magnitudes |
        the max of EACH band rides at FP8_MAX, two scales | one scale for the fused weight, which
        loses the small band's resolution; zero | an all-zero band | unit scale, zero bytes | NaN;
        widths | widths not tiling the rows | RuntimeError | a silently mis-sharded scale vector.
        Reverse: quantize the whole matrix at once -> the small band's max no longer rides at FP8_MAX.
        """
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
        """S19-02: block-count ceiling for non-multiple sizes."""
        assert FK.ceil_div(7, 3) == 3
        assert FK.ceil_div(6, 3) == 2

    def test_fp8_constants(self):
        """S19-03: the e4m3 value range."""
        assert FK.FP8_DTYPE == torch.float8_e4m3fn
        assert FK.FP8_MAX == 448.0 and FK.FP8_MIN == -448.0


class TestMXFP4Kernel:

    def test_packing_two_nibbles_per_byte(self):
        """S19-04/05: [R, 32] bf16 packs to [R, 16] int8 (two E2M1 nibbles per byte) with a
        per-row [R, 1] scale (MXFP4_BLOCK_SIZE=32 elements per scale)."""
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        scale = torch.ones(4, 1, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(x, scale)
        assert packed.shape == (4, 16) and packed.dtype == torch.int8
        assert out_scale.shape == (4, 1)
        assert MX.MXFP4_BLOCK_SIZE == 32

    def test_dequantized_values_land_on_the_e2m1_grid(self):
        """S19-04: dequantized / scale is exactly an E2M1 codepoint (nearest-neighbor on the
        {0, .5, 1, 1.5, 2, 3, 4, 6} x sign grid) -- a value off the grid is a packing bug. The
        output scale is recomputed per block as a power of two from the amax (the source scale
        fixes only geometry + dtype), so the oracle normalizes by it first."""
        x = torch.randn(8, 32, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(x, torch.ones(8, 1, dtype=torch.bfloat16))
        deq = MX.dequantize_mxfp4_e2m1(packed, out_scale).float()
        normalized = deq / out_scale.float()
        grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        for value in normalized.abs().flatten().tolist():
            assert min(abs(value - g) for g in grid) < 1e-3, f'{value} is off the E2M1 grid'

    def test_output_scale_is_a_power_of_two(self):
        """S19-04: the checkpoint declares ue8m0 scales -- only exact powers of two survive the
        e8m0 cast, so the kernel rounds the block scale up to one (never a perturbing rounding)."""
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        _, out_scale = MX.quantize_mxfp4_e2m1(x, torch.ones(4, 1, dtype=torch.bfloat16))
        exponents = torch.log2(out_scale.float()).flatten().tolist()
        for e in exponents:
            assert abs(e - round(e)) < 1e-3, f'scale exponent {e} is not integral'

    def test_constant_block_hand_computed_oracle(self):
        """S19-04: an independent hand-computed oracle, not a quantize->dequantize round trip.
        A constant 0.9 block: amax/6 = 0.15, ceil(log2(0.15)) = -2 so scale = 0.25; the
        normalized 0.9/0.25 = 3.6 sits between the 3.5 and 5.0 bucket edges so every element
        takes code 6 (value 4.0) -> each byte packs two 6-nibbles = 0x66, and dequantizing
        gives 4.0 * 0.25 = 1.0 exactly."""
        x = torch.full((1, 32), 0.9, dtype=torch.bfloat16)
        packed, out_scale = MX.quantize_mxfp4_e2m1(x, torch.ones(1, 1, dtype=torch.bfloat16))
        assert packed.view(torch.uint8).tolist() == [[0x66] * 16]
        assert out_scale.item() == 0.25
        assert MX.dequantize_mxfp4_e2m1(packed, out_scale).unique().tolist() == [1.0]

    def test_geometry_guards(self):
        """S19-05: an odd column count or a mis-shaped scale is rejected with the geometry named
        (a silent reshape would pack the wrong nibbles together)."""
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
    """S19-07: the pre-flight guards -- safe to call unconditionally, refusing exactly the
    combinations the quantized refit cannot serve."""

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
    """S19-09: rewrite a real on-disk BF16 export back into the source's packed format."""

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
    """S19-08: whether weight sync into this engine has to go through quantization."""

    def test_none_config_is_not_quantized(self):
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        assert is_quantized_sync_model(None) is False

    def test_deepseek_v4_hf_config_forces_quantized(self):
        """The MXFP4 refit is keyed off model_type, not just an Fp8Config -- a DeepSeek-V4
        engine without a block-FP8 quant_config still needs quantized sync."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        cfg = _Cfg(quant_config=None,
                   model_config=_Cfg(hf_config=_Cfg(model_type='deepseek_v4')))
        assert is_quantized_sync_model(cfg) is True

    def test_plain_model_is_not_quantized(self):
        from twinkle.sampler.vllm_sampler.quant_sync.manager import is_quantized_sync_model

        cfg = _Cfg(quant_config=None,
                   model_config=_Cfg(hf_config=_Cfg(model_type='qwen2')))
        assert is_quantized_sync_model(cfg) is False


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
    """S19-10: HF name -> vLLM module resolution, via the model's own mapper and the reverse
    packed-modules mapping."""

    def test_walk_stops_at_the_fused_moe_block(self):
        """S19-11: traversal stops at the fused-MoE block and resolves to the module that owns
        the expert weights -- descending into the expert index would fail (it is not a real
        submodule; vLLM's fused weight loader consumes it)."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import _walk_to_module

        model = _MoEModel()
        for name in ('layers.0.mlp.experts.3.w1.weight', 'layers.0.mlp.experts.7.w2.weight'):
            assert _walk_to_module(model, name) is model.layers[0].mlp.routed_experts

    def test_expert_module_duck_typing(self):
        """S19-11: expert-weight modules are recognized by the concrete classes when importable
        and by w13_weight/w2_weight duck typing otherwise."""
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
        """The NaN-logprobs regression anchor: a name that resolves to nothing must raise, not
        answer silently -- treating it as un-quantized would stream BF16 into a staged FP8
        parameter."""
        from twinkle.sampler.vllm_sampler.quant_sync.manager import get_module_from_param_name

        with pytest.raises(KeyError, match='Refusing to guess'):
            get_module_from_param_name(_MoEModel(), 'layers.0.nothere.weight')

    def test_mapper_none_and_exception_fall_back(self):
        """A model without a mapper passes the name through; a mapper raising falls back to
        the raw name (private API); a mapper dropping the name means the engine never loads
        that weight, so resolution answers None."""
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
    """S19-11: FP8 candidacy decided from the owning module's actual parameter dtype, with a
    leaf-name pre-screen and a per-name cache."""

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
        """P19: a per-tensor engine (``Fp8Config`` without ``weight_block_size``) was handed BLOCKWISE
        weights -- the first weight failed vLLM's shape assert. PLAN (case | input | expected |
        failure it kills): per-tensor | ``weight_block_size=None`` | ``weight`` + ``weight_scale``
        (one entry per logical width) | blockwise emission; block | (2, 2) | ``weight`` +
        ``weight_scale_inv`` of block-grid shape | the block path regressing.
        Reverse: defaulting the block size instead of reading None -> the first case fails on the suffix.
        """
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

        # E03/H06: a packed component (``in_proj_qkv``, 8192 rows) resolves onto the FUSED
        # ``in_proj_qkvz`` module whose logical_widths sum to 12288. The per-tensor branch must
        # tile the component's OWN rows, not the whole pack, and emit ONE scalar scale -- vLLM
        # fills every slot of a multi-index (tuple) shard with a single scale. Reverse: passing
        # module.logical_widths verbatim -> the kernel's 'do not tile the weight rows 8192' guard.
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
        """E03/H06 real topology: the stacked shard metadata is NOT on the owner's own mapper.

        The Qwen3.5 VL target's own ``hf_to_vllm_mapper`` only rewrites prefixes (shard None),
        and the Qwen3_5MTP drafter has no top-level mapper at all -- both keep the stacked
        ``.in_proj_qkv -> (0, 1, 2)`` entries on a NESTED module. The first fix only read the
        owner's own attribute, so the original red leg still raised 'Logical widths
        [2048, 2048, 4096, 4096] do not tile the weight rows 8192'. Reverse: dropping the
        nested scan (or the '.weight'-stripped packed fallback) reproduces that guard.
        """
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
        """No stacked mapper anywhere: the packed-position fallback must match the MODULE
        component ('q_proj'), not the trailing parameter leaf ('weight'). The first fix
        compared 'weight' against the component lists and always missed."""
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
    """E03/H06 second defect (unmasked by the widths fix): vLLM 0.27 quantizes a bf16
    checkpoint under ``Fp8Config`` with the ONLINE methods in ``quantization/online/fp8.py``
    (``Fp8Config.get_quant_method``), not the offline ``Fp8LinearMethod``. Patching only the
    offline classes recorded no pristine layout -> ``Staged 0 FP8 layers`` -> the refit streamed
    checkpoint-orientation tensors into the transposed inference-layout parameters and the first
    fused weight (visual ``attn.qkv`` [3072,1024] vs engine [1024,3072]) hit linear.py's shape
    assert. These tests lock: (1) the patcher list covers the online classes, (2) the wrapper +
    staging + re-process round-trip works for an online-style method (guard flag, single scalar
    scale, transpose, scale created only at post-load), (3) the sender streams checkpoint dtype
    (no pre-quantization) for online layers because their hook ignores any loaded scale.
    """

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
        """Full CPU round-trip with an online-style method: the fake mirrors the real
        ``Fp8PerTensorOnlineLinearMethod.process_weights_after_loading`` contract (guard flag,
        quantize from layer.weight ignoring any loaded scale, transpose, scale registered only
        here) and calls ``replace_parameter`` through the REAL online module namespace, which is
        exactly where the wrapper must patch it. The vLLM CUDA quant kernel has no CPU backend,
        so the numeric step uses twinkle's own CPU-capable per-tensor kernel.
        Reverse: drop the online patcher / the post-process scale record / the guard-flag clear
        and this fails (0 staged layers, or a shape-mismatch fold, or a never-requantized buffer).
        """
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
        """Online layers must NOT be pre-quantized on the sender side: their post-load hook
        derives weight AND scale from the staged checkpoint-dtype buffer and ignores any loaded
        scale, so streaming fp8 codes would be quantized twice (silently wrong values).
        Reverse: removing the online pass-through emits fp8 + a sibling scale and this fails.
        """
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
