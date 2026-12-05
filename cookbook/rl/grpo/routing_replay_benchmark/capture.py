# Copyright (c) ModelScope Contributors. All rights reserved.
"""在相同订单上独立采样采购操作，保存实际动作概率、路由及业务回报。"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    allowed = [tokenizer.encode(a, add_special_tokens=False) for a in ("A", "B")]
    assert all(len(a) == 1 for a in allowed)
    allowed = [a[0] for a in allowed]
    model = LLM(
        model=args.model,
        tensor_parallel_size=2,
        max_model_len=3072,
        max_num_seqs=32,
        max_num_batched_tokens=2048,
        enforce_eager=True,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.80,
        enable_return_routed_experts=True,
        logprobs_mode="processed_logprobs",
    )
    for split, count, seed in [("train", 8, 79), ("heldout", 4, 836)]:
        folder = args.output / split
        folder.mkdir()
        inputs, group_ids, metadata = [], [], []
        for group in range(count):
            cap = 65 + (seed + 11 * group) % 40
            # 供应商报价区间互有优势。完整报价由实际选择的供应商返回。
            amounts = [cap + (-1) ** group * (3 + group % 4), cap - (-1) ** group * (2 + group % 5)]
            fees = [(seed + group + j) % 4 for j in range(2)]
            stock_ids = [f"{split}-{group:02d}-{i:03d}" for i in range(20)]
            catalogue = " ".join(stock_ids)
            prompt = (
                f"Purchase controller. Order {group + seed}, maximum total ${cap}. "
                f"Eligible stock references: {catalogue}. "
                f"Supplier A usually quotes ${cap - 2} to ${cap + 6}; supplier B ${cap - 5} to ${cap + 4}. "
                "You may query one supplier. Choose A or B. After the quote, approve only when total is within budget."
            )
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                enable_thinking=False,
                add_generation_prompt=True,
                return_dict=False,
            )
            for _ in range(args.group_size):
                inputs.append({"prompt_token_ids": list(ids)})
                group_ids.append(group)
                metadata.append({"cap": cap, "amounts": amounts, "fees": fees})
        records = [[] for _ in inputs]
        latencies = []
        for turn in (0, 1):
            params = [
                SamplingParams(
                    max_tokens=1,
                    temperature=1.7,
                    top_p=1.0,
                    top_k=-1,
                    allowed_token_ids=allowed,
                    seed=seed * 100000 + turn * 1000 + i,
                    logprobs=2,
                )
                for i in range(len(inputs))
            ]
            begin = time.perf_counter()
            outputs = model.generate(inputs, params, use_tqdm=False)
            latencies.append(time.perf_counter() - begin)
            for i, res in enumerate(outputs):
                seq = res.outputs[0]
                act = list(seq.token_ids)
                assert len(act) == 1 and act[0] in allowed
                selected = allowed.index(act[0])
                row = metadata[i]
                routes = seq.routed_experts
                assert isinstance(routes, np.ndarray) and routes.ndim == 3
                ids = inputs[i]["prompt_token_ids"]
                np.save(folder / f"{i}-{turn}.npy", routes, allow_pickle=False)
                records[i].append(
                    {
                        "input_ids": ids,
                        "tokens": act,
                        "sampled_logps": [seq.logprobs[0][act[0]].logprob],
                        "route_shape": list(routes.shape),
                        "route_dtype": str(routes.dtype),
                        "action_logps": {str(k): float(v.logprob) for k, v in seq.logprobs[0].items() if k in allowed},
                    }
                )
                if turn == 0:
                    row["supplier"] = selected
                    row["price"] = row["amounts"][selected] + row["fees"][selected]
                    row["observation"] = (
                        f"Supplier {'AB'[selected]} quotes ${row['amounts'][selected]} plus ${row['fees'][selected]} fee. Budget ${row['cap']}. Choose A to buy or B to decline."
                    )
                    bridge = tokenizer.encode(
                        "\nTool: " + row["observation"] + "\nAssistant:", add_special_tokens=False
                    )
                    inputs[i] = {"prompt_token_ids": ids + act + bridge}
                else:
                    row["buy"] = selected == 0
                    row["reward"] = (
                        (1.0 if row["price"] <= row["cap"] else -1.0)
                        if row["buy"]
                        else (0.0 if row["price"] > row["cap"] else -0.5)
                    )
        for name, data in [
            ("records", records),
            ("group_ids", group_ids),
            ("rewards", [r["reward"] for r in metadata]),
            ("outcomes", metadata),
            (
                "sampling",
                {
                    "allowed_token_ids": allowed,
                    "temperature": 1.7,
                    "turn_seconds": latencies,
                    "groups": count,
                    "group_size": args.group_size,
                },
            ),
        ]:
            (folder / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False))
        if split == "train" and not any(
            len({metadata[g * args.group_size + j]["reward"] for j in range(args.group_size)}) > 1 for g in range(count)
        ):
            raise ValueError("所有训练组内回报相同，请检查采样输入")


if __name__ == "__main__":
    main()
