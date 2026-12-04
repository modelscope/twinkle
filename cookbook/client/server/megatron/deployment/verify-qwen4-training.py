"""Exercise the H20 service's Qwen4 Megatron trainer in the candidate image."""
import json
import math
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

MODEL = 'Qwen/Qwen4-35B-A3B'
REVISION = '04cbdb17f3178938b2528c7056c7115056fa285c'
PROFILE = Path(__file__).resolve().parents[1] / 'server_config_h20_3x8.yaml'


def training_config(snapshot, *, tiny=False):
    from twinkle.server.config import ServerConfig

    profile = OmegaConf.load(PROFILE)
    gateway, = [app for app in profile.applications if app.import_path == 'server']
    trainer, = [app for app in profile.applications if app.route_prefix == f'/api/v1/model/{MODEL}']
    if trainer.args.backend != 'megatron' or trainer.args.train_mode != 'lora':
        raise ValueError('The H20 Qwen4 profile must select Megatron LoRA training.')
    trainer.args.model_id = str(snapshot)
    del trainer.args.node_selector
    if tiny:
        trainer.args.nproc_per_node = trainer.args.device_group.ranks = 2
        trainer.args.device_mesh.dp_size = 1
        trainer.args.device_mesh.ep_size = 2
    return ServerConfig.model_validate({
        'applications': [OmegaConf.to_container(app, resolve=True) for app in (gateway, trainer)],
        'resources': OmegaConf.to_container(profile.resources),
        'trust_remote_code': profile.trust_remote_code,
        'http_options': {'host': '127.0.0.1', 'port': 8000},
    })


def token_loss(result, batch):
    total = 0.0
    count = 0
    for output, datum in zip(result.loss_fn_outputs, batch, strict=True):
        logprobs = output['logprobs'].tolist()
        if len(logprobs) != len(datum.model_input.to_ints()) or not all(map(math.isfinite, logprobs)):
            raise ValueError('Megatron returned incomplete or non-finite token log probabilities.')
        total -= math.fsum(logprobs)
        count += len(logprobs)
    return total / count


def model_metadata():
    from modelscope import snapshot_download

    return Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=[
        'config.json', 'tokenizer_config.json', 'tiktoken.model', '*.py', '*processor_config.json',
    ]))


def tiny_model(snapshot):
    import torch
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    # Retain the original vocabulary, one full attention cycle, PLE and MoE.
    # Shrink the n-gram table as well as the decoder, before allocating weights.
    raw = json.loads((snapshot / 'config.json').read_text())
    text = raw['text_config']
    text.update(hidden_size=64, num_hidden_layers=4, layer_types=text['layer_types'][:4],
                num_attention_heads=4, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
                moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_lowrank=16,
                linear_num_key_heads=4, linear_num_value_heads=4, indexer_budget=16,
                ple_embed_dim=32, ngram_vocab_size_base=256, split_ngram_parts=2,
                mtp=None, mtp_num_hidden_layers=0)
    raw['vision_config'].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                out_hidden_size=64, num_position_embeddings=16)
    torch.manual_seed(7)
    torch.set_num_threads(2)
    config = Qwen4MoeConfig.from_dict(raw, attn_implementation='eager')
    return Qwen4MoeForConditionalGeneration(config).to(torch.bfloat16)


def check_cpu(snapshot):
    import torch
    from transformers import AutoConfig, AutoProcessor

    print('Qwen4 packages:', ', '.join(f'{n}=={version(n)}' for n in
          ('torch', 'megatron-core', 'mcore-bridge', 'transformers', 'peft', 'tiktoken', 'xgrammar',
           'flash-linear-attention', 'fla-core')))
    if AutoConfig.from_pretrained(snapshot).model_type != 'qwen4_moe':
        raise ValueError('Expected a Qwen4 MoE checkpoint.')
    processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=True)
    tokens = processor.tokenizer.encode('Qwen4', add_special_tokens=False)
    if not tokens:
        raise ValueError('Empty tokens from the official Qwen4 processor')
    model = tiny_model(snapshot)
    ids = torch.tensor([tokens * 4])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model(input_ids=ids, labels=ids, use_cache=False).loss
    before.backward()
    optimizer.step()
    with torch.no_grad():
        after = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
    if not math.isfinite(before.item()) or not math.isfinite(after) or after >= before.item():
        raise ValueError(f'CPU update failed: {before.item()} -> {after}')
    print(f'CPU Qwen4 reference update passed ({sum(p.numel() for p in model.parameters()):,} parameters): '
          f'loss {before.item():.6f} -> {after:.6f}')


def write_tiny_snapshot(snapshot, destination):
    model = tiny_model(snapshot)
    # The published checkpoint keeps experts packed but splits the PLE table.
    # Transformers' default export also unpacks the experts, which is a different
    # checkpoint format from the one the Qwen4 Megatron bridge consumes.
    state = model.state_dict()
    text = model.config.text_config
    for layer in text.ple_layer_ids:
        prefix = f'model.language_model.layers.{layer - 1}.ple.ple_embedding.ngram_embedding'
        for i, part in enumerate(state.pop(f'{prefix}.weight').chunk(text.split_ngram_parts)):
            state[f'{prefix}.shard_{i}.weight'] = part.clone()
    model.save_pretrained(destination, state_dict=state, save_original_format=False, max_shard_size='32MB')
    # A warm hub cache can also contain production weight shards and their index.
    for pattern in ('*.py', '*.model', '*processor_config.json', 'tokenizer_config.json'):
        for asset in snapshot.glob(pattern):
            shutil.copy2(asset, destination / asset.name)


def check_training_kernels():
    from mcore_bridge.model.gpts.qwen4_exp import Qwen4ExpGDN
    from mcore_bridge.model.modules import gated_delta_net

    for name in ('causal_conv1d', 'l2norm', 'chunk_gated_delta_rule'):
        if not callable(getattr(gated_delta_net, name)):
            raise RuntimeError(f'{Qwen4ExpGDN.__name__} could not load FLA kernel {name}')


def train(config):
    from twinkle import init_tinker_client
    from twinkle.server.launcher import launch_server

    launch_server(config=config, ray_address='local', blocking=False)

    init_tinker_client()
    from tinker import ServiceClient, types

    client = ServiceClient(base_url='http://127.0.0.1:8000', api_key='build-smoke')
    trainer = client.create_lora_training_client(base_model=MODEL, rank=8)
    # Repeat the same supervised batch to measure the effect of two updates.
    batch = []
    for start in (1000, 2000):
        tokens = list(range(start, start + 8)) * 16 + [start]
        batch.append(types.Datum(
            model_input=types.ModelInput.from_ints(tokens=tokens[:-1]),
            loss_fn_inputs={'target_tokens': tokens[1:], 'weights': [1.0] * (len(tokens) - 1)},
        ))
    before = token_loss(trainer.forward(batch, 'cross_entropy').result(), batch)
    print(f'Initial loss: {before:.6f}')
    for step in (1, 2):
        loss = token_loss(trainer.forward_backward(batch, 'cross_entropy').result(), batch)
        trainer.optim_step(types.AdamParams(learning_rate=3e-4)).result()
        print(f'Optimizer step {step} completed, batch loss {loss:.6f}')
    after = token_loss(trainer.forward(batch, 'cross_entropy').result(), batch)
    if not after < before:
        raise RuntimeError(f'The repeated-batch loss did not decrease: {before} -> {after}.')
    checkpoint = trainer.save_state('build-smoke').result().path
    if not checkpoint:
        raise RuntimeError('The service returned no checkpoint path.')
    trainer.load_state(checkpoint).result()
    print(f'Qwen4 Megatron training passed: loss {before:.6f} -> {after:.6f}, checkpoint {checkpoint}')


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu']:
        check_cpu(model_metadata())
    elif sys.argv[1:] == ['--check-kernels']:
        check_training_kernels()
    elif sys.argv[1:2] == ['--write-tiny']:
        write_tiny_snapshot(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:] in (['--verify'], ['--verify-full']):
        import torch
        from modelscope import snapshot_download

        tiny = sys.argv[1] == '--verify'
        devices = 2 if tiny else 4
        if torch.cuda.device_count() != devices:
            raise RuntimeError(f'This check requires {devices} visible CUDA GPUs.')
        print('CUDA devices:', [torch.cuda.get_device_name(i) for i in range(devices)])
        with TemporaryDirectory() as temp:
            config = training_config(temp if tiny else snapshot_download(MODEL, revision=REVISION), tiny=tiny)
            spec, = config.training_config.models
            env = {**os.environ, **spec.env_vars}
            subprocess.run([sys.executable, '-u', __file__, '--check-kernels'], env=env, check=True)
            if tiny:
                subprocess.run([sys.executable, '-u', __file__, '--write-tiny', model_metadata(), temp],
                               env=env, check=True)
            train(config)
    else:
        raise SystemExit('Expected --cpu, --verify or --verify-full')
