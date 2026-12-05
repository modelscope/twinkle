"""测量多段工具训练的采样窗口。请求读取分片寄存器，回合结束时将历史压缩成观测序列。"""

import argparse
import logging
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import json
import torch
import torch_npu  # noqa: F401
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from twinkle.loss.grpo import GRPOLoss
from twinkle_agentic.async_rl.streaming_driver import StreamingDriver
from twinkle_agentic.rollout.multi_turn import RolloutStatus


def build_case(index, seed):
    rng = random.Random(seed + 100003 * index)
    registers = [rng.randrange(4) for _ in range(4)]
    source = rng.randrange(4)
    # 短案和长案分别访问 1、4 次，末步输出从未在初始问题中出现的寄存器值。
    hops = 1 if index % 4 in (0, 1) else 4
    return registers, source, hops


def encode(tok, kind, addr, obs):
    text = (
        f"Device {addr}: select a register A, B, C or D to read. "
        if kind == "read"
        else "Report the last register value using A, B, C or D. "
    )
    facts = ", ".join("ABCD"[v] for v in obs) or "empty"
    return tok.encode(f"{text}Observed values: {facts}. Answer:", add_special_tokens=False)


class Sampler:
    def __init__(self, model, tok, letters, seed):
        self.model, self.tok, self.letters, self.seed = model, tok, letters, seed
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.version_id = self.generated = 0

    def version(self):
        with self.lock:
            return self.version_id

    def sync(self, learner):
        with self.lock, torch.no_grad():
            source = dict(learner.named_parameters())
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(source[name])
            torch.npu.synchronize()
            self.version_id += 1

    def step(self, row, episode_id, session_wait=None):
        return self.pool.submit(self.sample, row, episode_id)

    def stop(self, row, episode_id=None):
        return None

    @torch.no_grad()
    def sample(self, row, episode_id):
        torch.npu.set_device(0)
        task, member = row["task"], row["sample_index"]
        registers, source, hops = build_case(task, self.seed)
        observations, segments = [], []
        with self.lock:
            # 训练器只能在这一局之后同步新版本，整个 episode 用同一套权重。
            version = self.version_id
            rng = torch.Generator().manual_seed(self.seed + task * 109 + member * 1931 + version * 17)
            for turn in range(hops + 1):
                prompt = encode(self.tok, "read" if turn < hops else "answer", source, observations)
                ids = torch.tensor([prompt], device="npu")
                scores = self.model(ids, use_cache=False, logits_to_keep=1).logits[0, -1, self.letters].float()
                logps = scores.log_softmax(-1).cpu()
                action = int(torch.multinomial(logps.exp(), 1, generator=rng))
                segments.append(
                    dict(
                        ids=prompt,
                        action=action,
                        old=float(logps[action]),
                        member=member,
                        segment_index=turn,
                        task=task,
                        sampled_version=version,
                    )
                )
                if turn < hops:
                    observations.append(registers[action])
                    source = registers[action]
            reward = int(action == observations[-1])
            for seg in segments:
                seg["reward"] = reward
            self.generated += 1
        return segments, RolloutStatus(
            episode_id=episode_id,
            done=True,
            turns=len(segments),
            env_reward=reward,
            token_lengths=(sum(len(s["ids"]) for s in segments), len(segments)),
            extra={"row_token_lengths": [(len(s["ids"]), 1) for s in segments]},
        )


def load_model(path):
    base = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("npu")
    return get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    ).eval()


def training_batches(driver, row_target):
    """Yield an optimizer batch once complete deliveries supply the requested rows."""
    rows, spans = [], []
    for group_rows, facts in driver:
        rows.extend(group_rows)
        spans.extend(facts["version_spans"])
        if len(rows) >= row_target:
            yield rows, {"version_spans": spans}
            rows, spans = [], []


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=716)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--group-delivery", action="store_true", help="按完整组交付，在训练端按行数合批")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.npu.set_device(0)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
    assert len(set(letters)) == 4
    learner = load_model(args.model)
    sampler = Sampler(load_model(args.model), tok, letters, args.seed)
    sampler.sync(learner)
    update = [p for p in learner.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(update, lr=2e-5)
    objective = GRPOLoss(beta=0, epsilon=0.2, enable_sampling_replay=True)
    data = [[{"task": i}] for i in range(1500)]
    driver = StreamingDriver(
        data,
        sampler,
        batch_size=2 if args.group_delivery else args.batch,
        num_generations=2,
        checkpoint_manager=sampler,
        max_steps=args.steps * ((args.batch + 1) // 2) if args.group_delivery else args.steps,
        max_staleness=0,
        sync_interval=1,
        max_group_regenerations=2,
    )
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start = time.perf_counter()
    trace = []
    try:
        batches = training_batches(driver, args.batch) if args.group_delivery else driver
        for step, (rows, facts) in enumerate(batches):
            groups = defaultdict(dict)
            for row in rows:
                groups[row["task"]][row["member"]] = row["reward"]
            assert all(sorted(members) == [0, 1] for members in groups.values())
            adv = [(r["reward"] - sum(groups[r["task"]].values()) / 2) * 2 for r in rows]
            width = max(len(r["ids"]) for r in rows)
            ids = torch.tensor([[tok.pad_token_id] * (width - len(r["ids"])) + r["ids"] for r in rows], device="npu")
            mask = torch.tensor([[0] * (width - len(r["ids"])) + [1] * len(r["ids"]) for r in rows], device="npu")
            position = (mask.cumsum(1) - 1).clamp_min(0)
            idx = torch.tensor([r["action"] for r in rows], device="npu").unsqueeze(1)
            old = torch.tensor([r["old"] for r in rows], device="npu").unsqueeze(1)
            advantages = torch.tensor(adv, device="npu", dtype=torch.float32).unsqueeze(1)
            labels = torch.ones_like(idx)
            losses = []
            norms = []
            for _ in range(args.epochs):
                scores = (
                    learner(ids, attention_mask=mask, position_ids=position, use_cache=False, logits_to_keep=1)
                    .logits[:, -1, letters]
                    .float()
                )
                chosen = scores.log_softmax(-1).gather(1, idx)
                loss = objective({"labels": labels}, {"logps": chosen}, old_logps=old, advantages=advantages)["loss"]
                opt.zero_grad()
                loss.backward()
                norms.append(float(torch.nn.utils.clip_grad_norm_(update, 1)))
                opt.step()
                losses.append(float(loss.detach()))
            sampler.sync(learner)
            torch.npu.synchronize()
            stats = driver.stats()
            trace.append(
                dict(
                    step=step + 1,
                    seconds=time.perf_counter() - start,
                    trained_rows=len(rows),
                    trained_episodes=2 * len(groups),
                    reward=sum(sum(d.values()) for d in groups.values()) / (2 * len(groups)),
                    loss=losses,
                    grad_norm=norms,
                    clipped_version_span=max(facts["version_spans"], default=0) if "version_spans" in facts else None,
                    policy_mismatch=sum(r["sampled_version"] != sampler.version_id - 1 for r in rows),
                    groups=list(groups),
                    stats=stats,
                    generated=sampler.generated,
                    peak_npu_bytes=torch.npu.max_memory_allocated(),
                )
            )
            (args.out / "curve.json").write_text(json.dumps(trace))
            logging.info(
                "第 %d 批，过期 %d 局，已采样 %d 局，耗时 %.2f 秒",
                step + 1,
                stats["dropped_stale"],
                sampler.generated,
                trace[-1]["seconds"],
            )
            if step + 1 >= args.steps:
                break
    finally:
        driver.close()
        sampler.pool.shutdown(wait=True)
    trace[-1]["drained_seconds"] = time.perf_counter() - start
    trace[-1]["drained_episodes"] = sampler.generated
    (args.out / "curve.json").write_text(json.dumps(trace))
    learner.save_pretrained(args.out / "adapter")
    logging.info("训练完成，LoRA 权重已保存到 %s", args.out / "adapter")


if __name__ == "__main__":
    main()
