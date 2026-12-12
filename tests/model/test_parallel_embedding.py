# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pathlib import Path
from torch import nn
from torch.distributed.tensor import DTensor
import pytest

from twinkle.model.parallel_embedding import (
    EmbeddingParallelConfig,
    ShardedParallelEmbedding,
    apply_embedding_parallel,
    check_parallel_embedding_hbm_budget,
    collect_oversized_cpu_embedding_keys,
    compute_embedding_row_partition,
    find_parallel_embedding_targets,
    parse_embedding_parallel_config,
)
from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
from twinkle.utils import DeviceMesh

_GIB = 1 << 30


class _ToyEngramBlock(nn.Module):
    """Minimal Engram block using raw ``engram.embed`` naming."""

    def __init__(self, num_embeddings: int, embed_dim: int, hidden_size: int):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, embed_dim)
        self.embed.weight.requires_grad_(False)
        self.proj = nn.Linear(embed_dim, hidden_size, bias=False)

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.embed(hash_ids).mean(dim=-2))


class _ToyPLEBlock(nn.Module):
    """Minimal transformers-style DeepSeek-V4.1 PLE block using ``ple.ngram_embedding``."""

    def __init__(self, num_embeddings: int, embed_dim: int, hidden_size: int):
        super().__init__()
        self.ngram_embedding = nn.Embedding(num_embeddings, embed_dim)
        self.ngram_embedding.weight.requires_grad_(False)
        self.kv_proj = nn.Linear(embed_dim, hidden_size, bias=False)

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        return self.kv_proj(self.ngram_embedding(hash_ids).mean(dim=-2))


class _ToyDecoderLayer(nn.Module):

    def __init__(self, hidden_size: int, engram: _ToyEngramBlock | None = None, ple: _ToyPLEBlock | None = None):
        super().__init__()
        self.engram = engram
        self.ple = ple
        self.fc = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        if self.engram is not None:
            hidden = hidden + self.engram(hash_ids)
        if self.ple is not None:
            hidden = hidden + self.ple(hash_ids)
        return self.fc(hidden)


class _ToyDeepSeekV41Model(nn.Module):
    _no_split_modules = ['_ToyDecoderLayer']

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, engram_rows: int = 37, ple_rows: int = 29):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.embed_tokens.weight.requires_grad_(False)
        self.layers = nn.ModuleList([
            _ToyDecoderLayer(hidden_size, engram=_ToyEngramBlock(engram_rows, 8, hidden_size)),
            _ToyDecoderLayer(hidden_size, ple=_ToyPLEBlock(ple_rows, 8, hidden_size)),
        ])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, hash_ids_0: torch.Tensor, hash_ids_1: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        hidden = self.layers[0](hidden, hash_ids_0)
        hidden = self.layers[1](hidden, hash_ids_1)
        return self.lm_head(hidden)


def _run_gloo_workers(world_size: int, fn, *args, timeout_s: float = 90.0):
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = f'file://{tmpdir}/pg'
        ctx = mp.get_context('spawn')
        error_queue = ctx.Queue()
        procs = []
        for rank in range(world_size):
            p = ctx.Process(target=_gloo_worker_entry, args=(rank, world_size, init_file, fn, args, error_queue))
            p.start()
            procs.append(p)
        for p in procs:
            p.join(timeout=timeout_s)
            if p.is_alive():
                for other in procs:
                    if other.is_alive():
                        other.kill()
                raise TimeoutError(f'{world_size}-rank Gloo test {fn.__name__} timed out after {timeout_s}s')
        errors = []
        while not error_queue.empty():
            errors.append(error_queue.get())
        if errors:
            raise AssertionError('Distributed worker failure:\n' + '\n---\n'.join(errors))
        for p in procs:
            assert p.exitcode == 0, f'Worker exited with code {p.exitcode}'


def _gloo_worker_entry(rank: int, world_size: int, init_file: str, fn, args, error_queue):
    import traceback

    os.environ['RANK'] = str(rank)
    os.environ['LOCAL_RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['LOCAL_WORLD_SIZE'] = str(world_size)
    os.environ['TWINKLE_MODE'] = 'local'
    os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
    try:
        dist.init_process_group(backend='gloo', init_method=init_file, rank=rank, world_size=world_size)
        fn(rank, world_size, *args)
    except Exception:
        error_queue.put(f'[rank {rank}] {traceback.format_exc()}')
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_compute_embedding_row_partition_exact_dsv41_and_small():
    # Real DeepSeek-V4.1 40-layer Engram table row counts (neither divisible by 32).
    for num_rows in (384_006_168, 384_016_682):
        ranges = [compute_embedding_row_partition(num_rows, 32, r) for r in range(32)]
        assert ranges[0][0] == 0
        assert ranges[-1][1] == num_rows
        for idx in range(31):
            assert ranges[idx][1] == ranges[idx + 1][0]
        counts = [end - start for start, end in ranges]
        assert sum(counts) == num_rows
        assert max(counts) - min(counts) == 1
        # Each die holds ~5.72 GiB BF16 instead of 183.11 GiB.
        max_shard_gib = (max(counts) * 256 * 2) / _GIB
        assert 5.70 < max_shard_gib < 5.75

    # num_embeddings < world_size: tail ranks cleanly receive 0 rows.
    small = [compute_embedding_row_partition(3, 4, r) for r in range(4)]
    assert small == [(0, 1), (1, 2), (2, 3), (3, 3)]

    with pytest.raises(ValueError):
        compute_embedding_row_partition(-1, 2, 0)
    with pytest.raises(ValueError):
        compute_embedding_row_partition(10, 0, 0)
    with pytest.raises(ValueError):
        compute_embedding_row_partition(10, 2, 2)


def test_parse_embedding_parallel_config_validation():
    default = parse_embedding_parallel_config(None)
    assert default.enabled == 'auto'
    assert default.min_param_bytes == _GIB
    assert default.check_hbm_budget is True

    assert parse_embedding_parallel_config(False).enabled is False
    assert parse_embedding_parallel_config('0').enabled is False
    assert parse_embedding_parallel_config('1').enabled is True
    assert parse_embedding_parallel_config('auto').enabled == 'auto'

    custom = parse_embedding_parallel_config({
        'enabled': True,
        'min_param_bytes': 0,
        'transfer_chunk_bytes': 1024,
        'check_hbm_budget': False,
    })
    assert custom.enabled is True
    assert custom.min_param_bytes == 0
    assert custom.transfer_chunk_bytes == 1024
    assert custom.check_hbm_budget is False

    with pytest.raises(ValueError, match='Unknown embedding_parallel config key'):
        parse_embedding_parallel_config({'bogus_key': 1})
    with pytest.raises(ValueError, match='transfer_chunk_bytes must be > 0'):
        parse_embedding_parallel_config({'transfer_chunk_bytes': 0})


def test_find_parallel_embedding_targets_matches_engram_and_ple_respects_guards():
    model = _ToyDeepSeekV41Model()
    # Add an unfrozen Engram table (should be skipped and flagged) and tie embed_tokens to lm_head.
    model.unfrozen_block = _ToyEngramBlock(19, 8, 16)
    model.unfrozen_block.embed.weight.requires_grad_(True)
    # Build a tied Engram table sharing weight with a sibling parameter.
    model.tied_engram = nn.Module()
    model.tied_engram.embed = nn.Embedding(19, 8)
    model.tied_engram.embed.weight.requires_grad_(False)
    model.tied_alias = nn.Parameter(model.tied_engram.embed.weight)

    cfg = EmbeddingParallelConfig(enabled='auto', min_param_bytes=0)
    eligible, skipped = find_parallel_embedding_targets(model, cfg)
    eligible_names = [name for name, _ in eligible]
    assert eligible_names == ['layers.0.engram.embed', 'layers.1.ple.ngram_embedding']
    assert 'embed_tokens' not in eligible_names

    skipped_map = {name: reason for name, _, reason in skipped}
    assert 'unfrozen_block.embed' not in skipped_map  # pattern requires engram.embed
    assert 'tied_engram.embed' not in skipped_map  # pattern requires engram.embed

    # Verify unfrozen & tied detection with matching pattern.
    model2 = nn.Module()
    model2.engram = nn.Module()
    model2.engram.embed = nn.Embedding(16, 8)
    model2.engram.embed.weight.requires_grad_(True)
    eligible2, skipped2 = find_parallel_embedding_targets(model2, cfg)
    assert eligible2 == []
    assert len(skipped2) == 1 and 'requires_grad=True' in skipped2[0][2]


def test_hbm_preflight_single_rank_dsv41_40l_geometry():
    # Use meta tensors to test exact DeepSeek-V4.1 40-layer 183.11 GiB x 2 sizes with zero host RAM.
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    with torch.device('meta'):
        e1 = nn.Embedding(384_006_168, 256, dtype=torch.bfloat16)
        e1.weight.requires_grad_(False)
        e14 = nn.Embedding(384_016_682, 256, dtype=torch.bfloat16)
        e14.weight.requires_grad_(False)
        model.layers[0].engram = nn.Module()
        model.layers[0].engram.embed = e1
        model.layers[1].engram = nn.Module()
        model.layers[1].engram.embed = e14

    cfg = EmbeddingParallelConfig(enabled='auto')
    # Single-rank (un-parallelized) on 61.28 GiB die MUST fail fast before unshard/forward!
    with pytest.raises(RuntimeError, match='un-parallelized oversized embedding'):
        check_parallel_embedding_hbm_budget(
            model,
            {},
            fsdp_mesh=None,
            config=cfg,
            mem_info_fn=lambda: (int(61.28 * _GIB), int(64 * _GIB)),
        )

    # Simulated 32-die sharded specs: 5.72 GiB x 2 + 0.25 GiB chunk + 1.0 GiB margin = ~12.69 GiB.
    specs_32 = {
        'layers.0.engram.embed.weight': {
            'local_num_embeddings': 12_000_193,
            'embedding_dim': 256,
            'element_size': 2,
            'world_size': 32,
        },
        'layers.1.engram.embed.weight': {
            'local_num_embeddings': 12_000_522,
            'embedding_dim': 256,
            'element_size': 2,
            'world_size': 32,
        },
    }
    # Clean 61.28 GiB free die passes preflight!
    check_parallel_embedding_hbm_budget(
        nn.Module(),
        specs_32,
        fsdp_mesh=None,
        config=cfg,
        mem_info_fn=lambda: (int(61.28 * _GIB), int(64 * _GIB)),
    )

    # External occupancy leaving only 2.28 GiB free (exact FB-113-15 secondary failure) fails fast!
    with pytest.raises(RuntimeError, match='2.28 / 64.00 GiB'):
        check_parallel_embedding_hbm_budget(
            nn.Module(),
            specs_32,
            fsdp_mesh=None,
            config=cfg,
            mem_info_fn=lambda: (int(2.28 * _GIB), int(64 * _GIB)),
        )


def _worker_asymmetric_hbm_preflight(rank: int, world_size: int):
    mesh = DeviceMesh.from_sizes(fsdp_size=world_size, dp_size=1, device_type='cpu')
    fsdp_mesh = mesh.to_torch_device_mesh()['fsdp']
    specs = {
        'layers.1.engram.embed.weight': {
            'local_num_embeddings': 12_000_193,
            'embedding_dim': 256,
            'element_size': 2,
            'world_size': 32,
        },
    }
    cfg = EmbeddingParallelConfig(enabled=True)
    # Only rank 1 suffers external HBM occupancy; BOTH ranks must raise cleanly without deadlock.
    free_bytes = int(60.0 * _GIB) if rank == 0 else int(2.28 * _GIB)
    with pytest.raises(RuntimeError, match='rank 1: EmbeddingParallel shard budget exceeds'):
        check_parallel_embedding_hbm_budget(
            nn.Module(),
            specs,
            fsdp_mesh=fsdp_mesh,
            config=cfg,
            mem_info_fn=lambda: (free_bytes, int(64 * _GIB)),
        )


def test_2rank_gloo_asymmetric_hbm_preflight_raises_on_all_ranks():
    _run_gloo_workers(2, _worker_asymmetric_hbm_preflight)


def _worker_3rank_sharded_lookup_bit_exact(rank: int, world_size: int):
    torch.manual_seed(20261212)
    num_embeddings = 17  # uneven across 3 ranks: 6, 6, 5
    embed_dim = 8
    ref_weight = torch.randn(num_embeddings, embed_dim, dtype=torch.bfloat16)

    for padding_idx in (None, 0):
        ref_emb = nn.Embedding(num_embeddings, embed_dim, padding_idx=padding_idx)
        with torch.no_grad():
            ref_emb.weight.copy_(ref_weight)
            if padding_idx is not None:
                ref_emb.weight[padding_idx].zero_()
        ref_emb.weight.requires_grad_(False)

        sharded = ShardedParallelEmbedding.from_embedding(
            ref_emb,
            group=dist.group.WORLD,
            rank=rank,
            world_size=world_size,
        )
        assert sharded.weight.requires_grad is False
        expected_rows = 6 if rank < 2 else 5
        assert tuple(sharded.weight.shape) == (expected_rows, embed_dim)

        # Distinct batch sizes, distinct sequence lengths, 3D hash_ids, and an empty rank!
        if rank == 0:
            ids = torch.tensor([[[0, 6, 12, 16], [5, 11, 15, 1]], [[16, 15, 0, 7], [8, 9, 10, 11]]], dtype=torch.long)
        elif rank == 1:
            ids = torch.tensor([[[16, 11, 6, 0], [1, 2, 13, 14], [12, 5, 4, 3]]], dtype=torch.long)
        else:
            ids = torch.empty((0, 0, 4), dtype=torch.long)

        out = sharded(ids)
        expected = ref_emb(ids)
        assert out.shape == expected.shape
        assert out.dtype == expected.dtype
        assert torch.equal(out, expected), f'rank {rank} mismatch for padding_idx={padding_idx}'

        # Second pass where all ranks are non-empty including tokens exclusively owned by rank 2.
        ids2 = torch.full((1, 2, 3), 12 + rank, dtype=torch.long)
        assert torch.equal(sharded(ids2), ref_emb(ids2))

    # Verify out-of-range index on rank 1 raises IndexError cleanly across ALL ranks.
    bad_ids = torch.tensor([1, 2], dtype=torch.long) if rank != 1 else torch.tensor([17], dtype=torch.long)
    with pytest.raises(IndexError, match='out of range'):
        sharded(bad_ids)


def test_3rank_gloo_sharded_lookup_bit_exact_distinct_batches_and_empty_rank():
    _run_gloo_workers(3, _worker_3rank_sharded_lookup_bit_exact)


def _worker_2rank_native_fsdp2_end_to_end(rank: int, world_size: int, use_meta: bool):
    torch.manual_seed(42)
    ref_model = _ToyDeepSeekV41Model(vocab_size=32, hidden_size=16, engram_rows=37, ple_rows=29)
    ref_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    if use_meta and rank != 0:
        with torch.device('meta'):
            model = _ToyDeepSeekV41Model(vocab_size=32, hidden_size=16, engram_rows=37, ple_rows=29)
    else:
        model = _ToyDeepSeekV41Model(vocab_size=32, hidden_size=16, engram_rows=37, ple_rows=29)
        model.load_state_dict(ref_sd)

    device_mesh = DeviceMesh.from_sizes(fsdp_size=world_size, dp_size=1, device_type='cpu')
    # Tiny transfer_chunk_bytes=128 forces multi-chunk P2P scatter across rows.
    strategy = NativeFSDPStrategy(
        device_mesh=device_mesh,
        mixed_precision='no',
        fsdp_config={
            'embedding_parallel': {
                'enabled': True,
                'min_param_bytes': 0,
                'transfer_chunk_bytes': 128,
                'check_hbm_budget': True,
            },
        },
        memory_efficient_init=use_meta,
        enable_ep=False,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2, foreach=False)
    wrapped_model, optimizer = strategy.wrap_model(model, optimizer)

    # 1. Verify BOTH Engram (engram.embed) and PLE (ple.ngram_embedding) are sharded and excluded from FSDP2.
    engram_mod = wrapped_model.layers[0].engram.embed
    ple_mod = wrapped_model.layers[1].ple.ngram_embedding
    assert isinstance(engram_mod, ShardedParallelEmbedding)
    assert isinstance(ple_mod, ShardedParallelEmbedding)
    assert not isinstance(engram_mod.weight, DTensor)
    assert not isinstance(ple_mod.weight, DTensor)
    assert engram_mod.weight.requires_grad is False
    assert ple_mod.weight.requires_grad is False
    assert tuple(engram_mod.weight.shape) == ((19 if rank == 0 else 18), 8)
    assert tuple(ple_mod.weight.shape) == ((15 if rank == 0 else 14), 8)

    # 2. Verify forward with distinct batches & sequence lengths matches reference model bit-for-bit on embeddings
    #    and numerically matches full model output.
    if rank == 0:
        input_ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
        h0 = torch.tensor([[[0, 18, 19, 36], [1, 20, 35, 2], [17, 18, 25, 30], [36, 0, 15, 22]]], dtype=torch.long)
        h1 = torch.tensor([[[0, 14, 15, 28], [2, 16, 27, 4], [13, 14, 20, 25], [28, 1, 10, 19]]], dtype=torch.long)
    else:
        input_ids = torch.tensor([[3, 7], [11, 15]], dtype=torch.long)
        h0 = torch.tensor([[[36, 19, 18, 0], [5, 24, 31, 9]], [[10, 28, 3, 21], [35, 16, 2, 19]]], dtype=torch.long)
        h1 = torch.tensor([[[28, 15, 14, 0], [6, 22, 11, 18]], [[9, 27, 4, 15], [14, 26, 3, 20]]], dtype=torch.long)

    assert torch.equal(engram_mod(h0), ref_model.layers[0].engram.embed(h0))
    assert torch.equal(ple_mod(h1), ref_model.layers[1].ple.ngram_embedding(h1))

    out = wrapped_model(input_ids, h0, h1)
    ref_out = ref_model(input_ids, h0, h1)
    assert torch.allclose(out, ref_out, atol=1e-5, rtol=1e-5)

    # 3. Verify backward + optimizer step updates trainable layers while sharded embeddings stay frozen.
    loss = out.square().mean()
    loss.backward()
    assert engram_mod.weight.grad is None
    assert ple_mod.weight.grad is None
    grad_count = sum(1 for p in wrapped_model.parameters() if p.requires_grad and p.grad is not None)
    assert grad_count > 0
    optimizer.step()
    optimizer.zero_grad()

    # 4. Verify get_full_state_dict gathers bit-identical full tables back onto CPU.
    full_sd = strategy.get_full_state_dict(wrapped_model)
    assert torch.equal(full_sd['layers.0.engram.embed.weight'], ref_sd['layers.0.engram.embed.weight'])
    assert torch.equal(full_sd['layers.1.ple.ngram_embedding.weight'], ref_sd['layers.1.ple.ngram_embedding.weight'])

    # 5. Verify load_full_state_dict with rank-0-only full weights scatters updated shards cleanly.
    new_engram_w = torch.arange(37 * 8, dtype=torch.float32).reshape(37, 8) * 0.01
    new_ple_w = torch.arange(29 * 8, dtype=torch.float32).reshape(29, 8) * -0.01
    if rank == 0:
        reload_sd = dict(full_sd)
        reload_sd['layers.0.engram.embed.weight'] = new_engram_w
        reload_sd['layers.1.ple.ngram_embedding.weight'] = new_ple_w
    else:
        reload_sd = {}
    strategy.load_full_state_dict(wrapped_model, reload_sd)

    ref_engram_new = nn.Embedding.from_pretrained(new_engram_w, freeze=True)
    ref_ple_new = nn.Embedding.from_pretrained(new_ple_w, freeze=True)
    assert torch.equal(engram_mod(h0), ref_engram_new(h0))
    assert torch.equal(ple_mod(h1), ref_ple_new(h1))


@pytest.mark.parametrize('use_meta', [True, False])
def test_2rank_gloo_native_fsdp2_end_to_end_engram_and_ple(use_meta: bool):
    _run_gloo_workers(2, _worker_2rank_native_fsdp2_end_to_end, use_meta)


def test_capture_pre_ep_state_skips_cloning_oversized_cpu_embeddings():
    model = _ToyDeepSeekV41Model()
    cfg = EmbeddingParallelConfig(enabled='auto', min_param_bytes=0)
    no_clone_keys = collect_oversized_cpu_embedding_keys(model, cfg)
    assert no_clone_keys == {'layers.0.engram.embed.weight', 'layers.1.ple.ngram_embedding.weight'}

    orig_engram_ptr = model.layers[0].engram.embed.weight.data_ptr()
    orig_fc_ptr = model.layers[0].fc.weight.data_ptr()

    mesh = DeviceMesh.from_sizes(fsdp_size=1, dp_size=1, device_type='cpu')
    strategy = NativeFSDPStrategy(
        device_mesh=mesh,
        mixed_precision='no',
        fsdp_config={'embedding_parallel': {'enabled': 'auto', 'min_param_bytes': 0}},
        memory_efficient_init=True,
        enable_ep=False,
    )
    strategy.is_pretrained_loading_source = lambda: True  # type: ignore[method-assign]
    strategy.capture_pre_ep_state_if_needed(model, enable_ep=True)
    captured = strategy._rank0_pre_ep_full_state_dict
    assert captured is not None
    # Frozen oversized CPU embedding reuses storage (0 extra RAM clone); regular params are cloned.
    assert captured['layers.0.engram.embed.weight'].data_ptr() == orig_engram_ptr
    assert captured['layers.0.fc.weight'].data_ptr() != orig_fc_ptr


def test_deepseek_v41_cookbook_wires_embedding_parallel_config():
    cookbook = Path(__file__).resolve().parents[2] / 'cookbook' / 'transformers' / 'ep_fsdp2_lora_deepseek_v41.py'
    src = cookbook.read_text(encoding='utf-8')
    assert "EMBEDDING_PARALLEL: str | bool = os.environ.get('EMBEDDING_PARALLEL', 'auto')" in src
    assert "'embedding_parallel':" in src
    assert "'enabled': EMBEDDING_PARALLEL" in src
