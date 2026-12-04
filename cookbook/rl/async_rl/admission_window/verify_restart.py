"""在独立进程中重载 Qwen3 LoRA、AdamW 和驱动状态，核验未训练行和最终参数。"""

import argparse
import hashlib
import logging
from concurrent.futures import Future
from pathlib import Path
from threading import Event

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


class TrackedFuture(Future):
    def __init__(self):
        super().__init__()
        self.tracked = Event()

    def add_done_callback(self, fn):
        super().add_done_callback(fn)
        self.tracked.set()


class GroupBarrier:
    """等驱动订阅八个 future，再按预设顺序交付两组。"""

    def __init__(self, sampler, order):
        self.sampler, self.order = sampler, order
        self.waiting = {}

    def step(self, row, episode_id, **kwargs):
        future = TrackedFuture()
        self.waiting.setdefault(row["task"], []).append((row, episode_id, future))
        if all(len(self.waiting.get(task, [])) == 4 for task in self.order):
            calls = [call for task in self.order for call in self.waiting.pop(task)]
            self.sampler.pool.submit(self._release, calls)
        return future

    def _release(self, calls):
        for _, _, reply in calls:
            reply.tracked.wait()
        for inputs, eid, reply in calls:
            try:
                reply.set_result(self.sampler.sample(inputs, eid))
            except Exception as exc:
                reply.set_exception(exc)

    def stop(self, row, episode_id=None):
        return self.sampler.stop(row, episode_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["save", "resume"])
    ap.add_argument("--model", required=True, help="本地 Qwen3-4B-Instruct-2507 权重目录")
    ap.add_argument("--out", required=True, type=Path, help="该实验的独立输出目录")
    ap.add_argument("--reverse-groups", action="store_true", help="先训练 A 组，恢复时让 B 组先完成")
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
    if args.reverse_groups:
        # 固定任务 4、5 各有四个成员，每局两个读取动作和一个回答。
        tasks = [4, 5]
        rollout = GroupBarrier(sampler, tasks if args.phase == "save" else list(reversed(tasks)))
    else:
        tasks = []
        for index in range(32):
            rewards = [
                sampler.sample({"task": index, "sample_index": m}, f"calibrate-{index}-{m}")[0][0]["reward"]
                for m in range(4)
            ]
            if min(rewards) < max(rewards):
                tasks.append(index)
                break
        if not tasks:
            raise RuntimeError("32 组均无组内奖励差异")
        rollout = sampler
    driver = ex.StreamingDriver(
        [[{"task": task}] for task in tasks],
        rollout,
        batch_size=24 if args.reverse_groups else 8,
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
        adv = torch.tensor([[adv[r["task"]][r["member"]]] for r in rows], device="npu")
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
            assert len(rows) == len(tasks) * 12
            reward = {task: {r["member"]: r["reward"] for r in rows if r["task"] == task} for task in tasks}
            if any(len(set(member.values())) < 2 for member in reward.values()):
                raise RuntimeError("组内没有奖励差异")
            adv = {
                task: {m: v - sum(members.values()) / len(members) for m, v in members.items()}
                for task, members in reward.items()
            }
            starts = weight_digest(net)
            trained = 12 if args.reverse_groups else 8
            if args.reverse_groups:
                assert all(r["task"] == tasks[0] for r in rows[:trained])
                metrics = [train(rows[:trained], adv)]
            else:
                metrics = [train(rows[:4], adv), train(rows[4:8], adv)]
            state = driver.state_dict(trained_rows=trained)
            torch.save(
                dict(
                    adapter={k: t.detach().cpu() for k, t in trainable.items()},
                    optimizer=opt.state_dict(),
                    driver=state,
                    tasks=tasks,
                    adv=adv,
                ),
                ck,
            )
            mid = weight_digest(net)
            metrics.append(train(rows[trained:], adv))
            report = dict(
                all_keys=keys(rows),
                expected=keys(rows[trained:]),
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
            if snapshot.get("tasks", tasks) != tasks:
                raise ValueError("save 与 resume 的任务配置不一致")
            if "tasks" not in snapshot:
                snapshot["adv"] = {tasks[0]: snapshot["adv"]}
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
