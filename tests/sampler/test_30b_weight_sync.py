#!/usr/bin/env python
# Copyright (c) ModelScope Contributors. All rights reserved.

"""Test weight sync with Qwen3-30B-A3B-Base (MoE ~30B params).

Verifies:
  1. Streaming weight sync does NOT OOM on rollout GPUs.
  2. vllm_tp > 1 does NOT hang during sync.

Usage:
    # Test: 2 model GPUs + 2 sampler GPUs, TP=2
    CUDA_VISIBLE_DEVICES=0,1,2,3 python tests/sampler/test_30b_weight_sync.py \
        --model-gpus 2 --sampler-gpus 2 --vllm-tp 2

    # Test: 4 model GPUs + 4 sampler GPUs, TP=1
    python tests/sampler/test_30b_weight_sync.py \
        --model-gpus 4 --sampler-gpus 4 --vllm-tp 1
"""
import argparse
import datetime
import os
import pytest
import sys
import time

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_LOGGING_LEVEL'] = 'WARNING'
os.environ['NCCL_CUMEM_ENABLE'] = '0'

MODEL_ID = os.environ.get('TEST_MODEL_ID', 'Qwen/Qwen3-30B-A3B-Base')

# Tiering instead of a hard skip: daily-only, needs 3 GPUs at the pytest defaults
# (2 model + 1 sampler). The 30B MoE weights must already be cached -- this suite's
# contract is streaming-sync OOM/hang on a large MoE, not downloading 60GB in CI.
SKIP_MODEL_DOWNLOAD = os.getenv('SKIP_MODEL_DOWNLOAD', 'false').lower() == 'true'


def _model_cached():
    try:
        from modelscope.hub.snapshot_download import snapshot_download
        return bool(snapshot_download(MODEL_ID, local_files_only=True))
    except Exception:
        return False


pytestmark = [
    pytest.mark.slow,
    pytest.mark.accel(3),
    pytest.mark.skipif(SKIP_MODEL_DOWNLOAD or not _model_cached(),
                       reason='30B MoE weights not cached (or SKIP_MODEL_DOWNLOAD set)'),
]


@pytest.fixture(autouse=True)
def _twinkle_ray_isolation():
    # twinkle.initialize is once-per-process: RayHelper caches the ResourceManager from the FIRST
    # call and the shared registry's group config is first-write-wins. When the tiered suite runs
    # several ray-mode weight-sync tests in one pytest process, a later test's different topology
    # is silently ignored (it inherits this test's groups/placements) and leaked actors keep GPU
    # memory. Release everything after each test so the next initialize builds its own topology.
    yield
    import twinkle
    twinkle.shutdown()


# For MoE models, vLLM does not support LoRA on expert layers.
# Only target attention QKV + output projection.
LORA_TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj']


def log(msg):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


def get_model_path():
    try:
        from modelscope.hub.snapshot_download import snapshot_download
        _cache = snapshot_download(MODEL_ID, local_files_only=True)
        if _cache:
            return _cache
    except Exception:
        pass
    return MODEL_ID


def test_weight_sync(model_gpus: int = 2, sampler_gpus: int = 1, vllm_tp: int = 1):
    from peft import LoraConfig

    import twinkle
    from twinkle import DeviceGroup, DeviceMesh
    from twinkle.checkpoint_engine import CheckpointEngineManager
    from twinkle.data_format import Trajectory
    from twinkle.data_format.sampling import SamplingParams
    from twinkle.model.transformers import TransformersModel
    from twinkle.sampler import vLLMSampler
    from twinkle.template import Template

    total_gpus = model_gpus + sampler_gpus
    n_sampler_actors = sampler_gpus // vllm_tp
    model_path = get_model_path()

    log('=' * 70)
    log(f'TEST: Weight Sync with {MODEL_ID}')
    log(f'  Model GPUs    : {model_gpus}')
    log(f'  Sampler GPUs  : {sampler_gpus} (vllm_tp={vllm_tp}, actors={n_sampler_actors})')
    log(f'  LoRA targets  : {LORA_TARGET_MODULES}')
    log(f'  Model path    : {model_path}')
    log('=' * 70)

    twinkle.initialize(
        mode='ray',
        nproc_per_node=total_gpus,
        groups=[
            DeviceGroup(
                name='model',
                ranks=list(range(model_gpus)),
                device_type='GPU',
                gpus_per_worker=1,
            ),
            DeviceGroup(
                name='sampler',
                ranks=list(range(model_gpus, total_gpus)),
                device_type='GPU',
                gpus_per_worker=vllm_tp,
            ),
        ],
    )

    # Model — FSDP across model_gpus
    model_mesh = DeviceMesh.from_sizes(world_size=model_gpus, dp_size=model_gpus)
    model = TransformersModel(
        model_id=model_path,
        device_mesh=model_mesh,
        remote_group='model',
    )

    # Add LoRA — only attention layers, not expert MLP
    lora_config = LoraConfig(
        target_modules=LORA_TARGET_MODULES,
        r=8,
        lora_alpha=32,
        lora_dropout=0.05,
    )
    model.add_adapter_to_model('default', lora_config, gradient_accumulation_steps=1)

    # Sampler — Twinkle sees n_sampler_actors workers, not total GPUs.
    # vLLM TP is internal to each actor.
    sampler_mesh = DeviceMesh.from_sizes(
        world_size=n_sampler_actors,
        dp_size=n_sampler_actors,
    )
    sampler = vLLMSampler(
        model_id=model_path,
        engine_args={
            'load_format': 'dummy',
            'gpu_memory_utilization': 0.8,
            'max_model_len': 256,
            'enforce_eager': True,
            'enable_sleep_mode': False,
            'tensor_parallel_size': vllm_tp,
            'max_loras': 1,
            'enable_lora': True,  # vLLM LoRA + MoE + TP>1 has a bug in dummy run
        },
        device_mesh=sampler_mesh,
        remote_group='sampler',
    )
    sampler.set_template(Template, model_id=model_path)

    log('Waiting for vLLM initialization...')
    time.sleep(5)

    # Print GPU memory before sync
    log('\n--- GPU memory BEFORE weight sync ---')
    os.system('nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader')

    # Weight sync
    log('\n--- Starting weight sync ---')
    manager = CheckpointEngineManager(model=model, sampler=sampler)

    # Base model sync
    sync_start = time.time()
    # Current contract (same as test_weight_sync.py, re-anchored in 139cfed5): an enable_lora
    # receiver takes merge_and_sync=False -- the first call syncs the base (renamed to vLLM's
    # .base_layer params), later calls sync only the LoRA delta of the auto-detected default
    # adapter. The default merge_and_sync=True sends canonical names the LoRA-wrapped receiver
    # does not expose (embed_tokens.weight vs embed_tokens.base_layer.weight).
    manager.sync_weights(merge_and_sync=False)
    # lora-only incremental
    manager.sync_weights(merge_and_sync=False)
    base_time = time.time() - sync_start
    log(f'  Base weight sync completed in {base_time:.2f}s')

    # Print GPU memory after base sync
    log('\n--- GPU memory AFTER base sync ---')
    os.system('nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader')

    sampler.reset_prefix_cache()
    lora_time = 0.0

    # Quick sample to verify model works
    log('\n--- Sampling after sync ---')
    traj = Trajectory(messages=[{'role': 'user', 'content': 'What is 2+2?'}])
    responses = sampler.sample(traj, SamplingParams(max_tokens=32, temperature=0.0))
    if callable(responses):
        responses = responses()
    texts = []
    for response in responses:
        if response and response.sequences:
            tokens = response.sequences[0].tokens
            if hasattr(tokens, 'tolist'):
                tokens = tokens.tolist()
            from modelscope import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            text = tok.decode(tokens, skip_special_tokens=True)
            texts.append(text)
            log(f"  Output: '{text[:200]}'")

    log('\n--- PASS: Weight sync completed without OOM or hang ---')
    log(f'  Base sync: {base_time:.2f}s, LoRA sync: {lora_time:.2f}s')
    sampler.shutdown()
    assert base_time > 0, base_time  # a real sync was timed; reaching here IS the rest of the check
    # The sample above used to be logged and discarded, so a sync that left the engine mute still
    # passed. Require decoded text -- the point of sampling after a sync is that the receiver generates.
    assert any(t.strip() for t in texts), 'no decoded text after sync — the sampler produced nothing'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-gpus', type=int, default=2)
    parser.add_argument('--sampler-gpus', type=int, default=1)
    parser.add_argument('--vllm-tp', type=int, default=1)
    args = parser.parse_args()

    log(f'Test config: model_gpus={args.model_gpus}, sampler_gpus={args.sampler_gpus}, vllm_tp={args.vllm_tp}')

    try:
        success = test_weight_sync(args.model_gpus, args.sampler_gpus, args.vllm_tp)
    except Exception as e:
        log(f'\nTest FAILED with exception: {e}')
        import traceback
        traceback.print_exc()
        success = False

    log(f"\nRESULT: {'PASS' if success else 'FAIL'}")
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
