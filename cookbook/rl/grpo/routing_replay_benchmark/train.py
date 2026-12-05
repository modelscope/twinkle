# Copyright (c) ModelScope Contributors. All rights reserved.
"""使用已采集的采购轨迹训练并逐步核对三种路由传递方式。"""

import argparse
import hashlib
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from twinkle.advantage.estimate import compute_advantages
from twinkle.data_format import SampleResponse, SampledSequence
from twinkle.loss import GRPOLoss
from twinkle.template.base import Template


def load_attach(path):
    source = path / "src/twinkle/sampler/generation.py"
    spec = importlib.util.spec_from_file_location("measured_generation_" + path.name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attach_features


def read_data(path):
    def read(name):
        return json.loads((path / (name + ".json")).read_text())

    records, rewards, groups = read("records"), read("rewards"), read("group_ids")
    sampling = read("sampling")
    advantages = {}
    by_group = {}
    for group in sorted(set(groups)):
        members = [i for i, key in enumerate(groups) if key == group]
        vals = compute_advantages(
            [rewards[i] for i in members], len(members), advantage_estimator="rloo", scale_rewards="none"
        )
        advantages.update(zip(members, vals))
        by_group[group] = members
    for i, episode in enumerate(records):
        for turn, call in enumerate(episode):
            call["route"] = np.load(path / f"{i}-{turn}.npy", allow_pickle=False)
            assert call["route"].shape == tuple(call["route_shape"])
            assert len(call["tokens"]) == 1
    return records, rewards, by_group, advantages, sampling


def parameter_hash(params):
    h = hashlib.sha256()
    for name, value in params:
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def model_and_gate(args):
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full_depth = config.num_hidden_layers
    config.num_hidden_layers = args.layers
    placement = {"": "npu:0"}
    if args.layers == full_depth:
        placement = {
            "model.embed_tokens": "npu:0",
            "model.rotary_emb": "npu:0",
            "model.norm": "npu:1",
            "lm_head": "npu:1",
        }
        placement.update({f"model.layers.{i}": f"npu:{int(i >= full_depth // 2)}" for i in range(full_depth)})
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=config,
        dtype=torch.bfloat16,
        device_map=placement,
        attn_implementation="eager",
        local_files_only=True,
    )
    torch.manual_seed(args.seed)
    model = get_peft_model(
        base,
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0, task_type="CAUSAL_LM"),
    )
    model.eval()
    target = {}

    def gate(layer):
        def replay(_mod, _inputs, output):
            logits, original_weights, original_ids = output
            selected = target[layer].to(logits.device)
            assert original_ids.shape == selected.shape
            weights = logits.float().softmax(-1).gather(-1, selected)
            weights = weights / weights.sum(-1, keepdim=True)
            return logits, weights.to(original_weights.dtype), selected

        return replay

    for layer, block in enumerate(base.model.layers):
        block.mlp.gate.register_forward_hook(gate(layer))
    trainable = [(n, v) for n, v in model.named_parameters() if v.requires_grad]
    assert trainable and all("lora_" in n for n, _ in trainable)
    return base, target, trainable, full_depth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--patch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=716)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--repeat-baseline", action="store_true", help="主对照后额外运行一次原版以验证可重复性")
    p.add_argument("--layers", type=int, default=48)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    torch.use_deterministic_algorithms(True)
    torch.npu.set_device(0)
    src = {"original": load_attach(args.base), "callback": load_attach(args.base), "compact": load_attach(args.patch)}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    template = Template(str(args.model), processor=tokenizer, max_length=3072, enable_thinking=False)
    records, rewards, groups, advantages, sampling = read_data(args.data)
    support = sampling["allowed_token_ids"]
    temp = sampling["temperature"]
    action_codes = torch.tensor(support, device="npu")
    base, target, trainable, full_depth = model_and_gate(args)
    simple_loss = GRPOLoss()
    initial = [p.detach().cpu().clone() for _, p in trainable]
    order = list(groups)
    random.Random(args.seed).shuffle(order)
    # 每步消费同一问题的完整组，三臂顺序由种子轮换。
    arms = ["original", "callback", "compact"]
    offset = args.seed % 3
    arms = arms[offset:] + arms[:offset]
    if args.repeat_baseline:
        arms.append("original_repeat")
        src["original_repeat"] = src["original"]
    for arm in arms:
        with torch.no_grad():
            for (_, param), value in zip(trainable, initial):
                param.copy_(value)
        optim = torch.optim.AdamW([p for _, p in trainable], lr=2e-5, weight_decay=0.0, foreach=False)
        with (args.output / (arm + ".jsonl")).open("w", encoding="utf8") as file:
            for step in range(args.steps):
                members = groups[order[step % len(order)]]
                torch.npu.synchronize()
                start = time.perf_counter()
                features = []
                for i in members:
                    for turn, call in enumerate(records[i]):
                        raw = call["route"]
                        prompt = call["input_ids"]
                        token = call["tokens"][0]
                        prefix = {
                            "input_ids": prompt,
                            "labels": [-100] * len(prompt),
                            "completion_mask": [0] * len(prompt),
                            "messages": [],
                        }
                        seq = SampledSequence(
                            stop_reason="length", tokens=[token], decoded=tokenizer.decode([token]), routed_experts=raw
                        )
                        src[arm](template, [SampleResponse(sequences=[seq], prompt_token_ids=prompt)], {0: prefix})
                        row = seq.new_input_feature
                        if arm == "callback":
                            row["routed_experts"] = np.asarray(row["routed_experts"], dtype=raw.dtype)
                        assert isinstance(row["routed_experts"], list) == (arm in ("original", "original_repeat"))
                        features.append((row, call, i))
                attach = time.perf_counter() - start
                begin = time.perf_counter()
                optim.zero_grad(set_to_none=True)
                losses = []
                for turn in range(2):
                    entries = features[turn::2]
                    contexts = [row["input_ids"][:-1] for row, _, _ in entries]
                    lengths = [len(ids) for ids in contexts]
                    width = max(lengths)
                    tokens = torch.tensor(
                        [ids + [tokenizer.eos_token_id] * (width - len(ids)) for ids in contexts], device="npu"
                    )
                    lengths_tensor = torch.tensor(lengths, device="npu")
                    mask = torch.arange(width, device="npu")[None, :] < lengths_tensor[:, None]
                    slices = []
                    for (row, _, _), length in zip(entries, lengths):
                        values = np.asarray(row["routed_experts"], dtype=np.uint8)[:length, : args.layers, :]
                        assert values.shape[0] == length
                        slices.append(np.pad(values, ((0, width - length), (0, 0), (0, 0)), mode="edge"))
                    captured = torch.from_numpy(np.stack(slices)).to("npu", dtype=torch.long)
                    for layer in range(args.layers):
                        target[layer] = captured[:, :, layer, :].reshape(-1, captured.size(-1))
                    states = base.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
                    hidden = states[
                        torch.arange(len(entries), device=states.device), lengths_tensor.to(states.device) - 1
                    ]
                    head = base.get_output_embeddings().weight.index_select(
                        0, action_codes.to(base.get_output_embeddings().weight.device)
                    )
                    logps = (torch.nn.functional.linear(hidden.to(head.device), head).float() / temp).log_softmax(-1)
                    ids = torch.tensor([support.index(c["tokens"][0]) for _, c, _ in entries], device="npu")
                    chosen = logps.gather(1, ids.to(logps.device)[:, None]).to(ids.device)
                    old = torch.tensor([[c["sampled_logps"][0]] for _, c, _ in entries], device="npu")
                    adv = torch.tensor([[advantages[i]] for _, _, i in entries], device="npu")
                    value = (
                        simple_loss({"labels": ids[:, None]}, {"logps": chosen}, old_logps=old, advantages=adv)["loss"]
                        / 2
                    )
                    value.backward()
                    losses.append(float(value.detach()))
                norm = float(torch.nn.utils.clip_grad_norm_([v for _, v in trainable], 1.0, foreach=False))
                optim.step()
                torch.npu.synchronize()
                compute = time.perf_counter() - begin
                step_s = time.perf_counter() - start
                h = parameter_hash(trainable)
                line = {
                    "step": step + 1,
                    "seed": args.seed,
                    "arm": arm,
                    "group": order[step % len(order)],
                    "episodes": len(members),
                    "reward": sum(rewards[i] for i in members) / len(members),
                    "loss": sum(losses),
                    "grad_norm": norm,
                    "digest": h,
                    "attach_s": attach,
                    "train_s": compute,
                    "step_s": step_s,
                    "depth": args.layers,
                    "source_depth": full_depth,
                }
                file.write(json.dumps(line) + "\n")
                file.flush()


if __name__ == "__main__":
    main()
