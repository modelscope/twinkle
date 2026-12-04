"""在独立进程中重载 Qwen3 LoRA、AdamW 和驱动状态，核验未训练行和最终参数。"""

import argparse
import hashlib
import logging
from pathlib import Path

import json
import torch
import torch_npu  # noqa: F401
import train_window as ex


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def weight_digest(model):
    sha = hashlib.sha256()
    for name, tensor in sorted(model.named_parameters()):
        if tensor.requires_grad:
            sha.update(name.encode())
            sha.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def keys(rows):
    return [
        [r["task"], r["member"], r["segment_index"], digest([r["ids"], r["action"], r["old"], r["reward"]])]
        for r in rows
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["save", "resume"])
    ap.add_argument("--model", required=True, help="本地 Qwen3-4B-Instruct-2507 权重目录")
    ap.add_argument("--out", required=True, type=Path, help="该实验的独立输出目录")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.phase == "save" and any((args.out / f).exists() for f in ("checkpoint.pt", "save.json", "resume.json")):
        ap.error("输出目录已有实验结果，请换一个目录")
    if args.phase == "resume" and not all((args.out / f).is_file() for f in ("checkpoint.pt", "save.json")):
        ap.error("同一目录中缺少 save 阶段的 checkpoint.pt 或 save.json")
    logging.basicConfig(level=logging.INFO)
    original = ex.build_case

    def two_reads(index, seed):
        regs, addr, _ = original(index, seed)
        return regs, addr, 2

    ex.build_case = two_reads
    model_path = args.model
    seed = 716
    torch.npu.set_device(0)
    torch.manual_seed(seed)
    tok = ex.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
    net = ex.load_model(model_path)
    sampler = ex.Sampler(ex.load_model(model_path), tok, letters, seed)
    sampler.sync(net)
    trainable = {k: v for k, v in net.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW(list(trainable.values()), lr=2e-5)
    obj = ex.GRPOLoss(beta=0, epsilon=0.2, enable_sampling_replay=True)
    # 恢复正确性实验专门选取有真实组内差异的一组。排序和入选条件在两臂完全一致。
    case_index = None
    for index in range(32):
        outcomes = [
            sampler.sample({"task": index, "sample_index": m}, f"calibrate-{index}-{m}")[0][0]["reward"]
            for m in range(4)
        ]
        if min(outcomes) != max(outcomes):
            case_index = index
            break
    if case_index is None:
        raise RuntimeError("32 组均无组内奖励差异")
    data = [[{"task": case_index}]]
    driver = ex.StreamingDriver(
        data,
        sampler,
        batch_size=8,
        num_generations=4,
        checkpoint_manager=sampler,
        max_steps=1,
        max_staleness=0,
        sync_interval=1,
    )

    def train(rows, adv):
        W = max(len(r["ids"]) for r in rows)
        ids = torch.tensor([[tok.pad_token_id] * (W - len(r["ids"])) + r["ids"] for r in rows], device="npu")
        mask = torch.tensor([[0] * (W - len(r["ids"])) + [1] * len(r["ids"]) for r in rows], device="npu")
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        actions = torch.tensor([[r["action"]] for r in rows], device="npu")
        old = torch.tensor([[r["old"]] for r in rows], device="npu")
        adv = torch.tensor([[adv[r["member"]]] for r in rows], device="npu")
        logits = (
            net(ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
            .logits[:, -1, letters]
            .float()
        )
        lp = logits.log_softmax(-1).gather(1, actions)
        loss = obj({"labels": torch.ones_like(actions)}, {"logps": lp}, old_logps=old, advantages=adv)["loss"]
        opt.zero_grad()
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1))
        opt.step()
        return [loss.item(), norm]

    ck = args.out / "checkpoint.pt"
    report = {}
    try:
        if args.phase == "save":
            rows, _ = next(iter(driver))
            assert len(rows) == 12
            reward = {r["member"]: r["reward"] for r in rows}
            avg = sum(reward.values()) / len(reward)
            adv = {k: v - avg for k, v in reward.items()}
            starts = weight_digest(net)
            metrics = [train(rows[:4], adv), train(rows[4:8], adv)]
            state = driver.state_dict(trained_rows=8)
            torch.save(
                dict(
                    adapter={k: t.detach().cpu() for k, t in trainable.items()},
                    optimizer=opt.state_dict(),
                    driver=state,
                    adv=adv,
                ),
                ck,
            )
            mid = weight_digest(net)
            metrics.append(train(rows[8:], adv))
            report = dict(
                all_keys=keys(rows),
                expected=keys(rows[8:]),
                reward=reward,
                curve=metrics,
                initial_hash=starts,
                checkpoint_hash=mid,
                final_hash=weight_digest(net),
                optimizer_steps=int(next(iter(opt.state.values()))["step"].item()),
                handed=state["handed"],
                skip=state["replay_skip_rows"],
            )
        else:
            snapshot = torch.load(ck, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, t in trainable.items():
                    t.copy_(snapshot["adapter"][name])
            opt.load_state_dict(snapshot["optimizer"])
            driver.load_state_dict(snapshot["driver"])
            current = weight_digest(net)
            restored = next(iter(driver), None)
            rows = restored[0] if restored else []
            metrics = [train(rows, snapshot["adv"])] if rows else []
            ref = json.loads((args.out / "save.json").read_text())
            report = dict(
                rows=len(rows),
                keys=keys(rows),
                expected_keys=ref["expected"],
                exact_rows=keys(rows) == ref["expected"],
                restored_parameter_hash_ok=current == ref["checkpoint_hash"],
                matches_uninterrupted=weight_digest(net) == ref["final_hash"],
                restored_final_hash=weight_digest(net),
                optimizer_steps=int(next(iter(opt.state.values()))["step"].item()),
                curve=metrics,
            )
    finally:
        driver.close()
        sampler.pool.shutdown(wait=True)
    (args.out / (args.phase + ".json")).write_text(json.dumps(report, indent=2))
    logging.info("%s 阶段完成：AdamW 已运行 %s 步；结果在 %s", args.phase, report["optimizer_steps"], args.out)


if __name__ == "__main__":
    main()
