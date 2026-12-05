# 多轮 MoE 路由重放训练基准

在 R3（Rollout Routing Replay）训练中，采样器记录每个输入位置、每个 MoE 层的专家编号。训练时，策略按照各次采样实际选择的专家重新计算动作概率。这个示例测量把 vLLM 的原生路由数组附加到 Twinkle 训练样本，再完成反向传播和参数更新的时间。

## 采样和训练

需要两张可用的 Ascend NPU、兼容的 `torch_npu` 和 vLLM-Ascend，以及本地 Qwen3-30B-A3B 模型。模型的 48 个解码层分别放在两张卡上，各运行 24 层。基准使用全模型 BF16 前向，训练 Q/V 投影的 LoRA 参数。A3 实验使用 Python 3.11.10、PyTorch 2.10.0、torch-npu 2.10.0.post7、Transformers 5.19.0。采样端使用 vLLM 0.33 系列的 Ascend 环境，要求能够返回 `CompletionOutput.routed_experts`。采样与训练可在各自兼容的环境中分开执行。

设置 `PATCH` 为包含此示例的检出目录，`BASE` 为原版开发提交的独立检出目录，`MODEL` 指向本地模型。命令从一个可写目录执行。

```bash
export PATCH=/path/to/twinkle-with-change
export BASE=/path/to/twinkle-dev-baseline
export MODEL=/path/to/Qwen3-30B-A3B
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONPATH="$PATCH/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1
BENCH="$PATCH/cookbook/rl/grpo/routing_replay_benchmark"

python "$BENCH/capture.py" --model "$MODEL" --output procurement
for seed in 717 718 716; do
  extra=()
  if [[ "$seed" == 717 ]]; then extra+=(--repeat-baseline); fi
  python "$BENCH/train.py" --model "$MODEL" --data procurement/train \
    --base "$BASE" --patch "$PATCH" --output "run-$seed" --seed "$seed" "${extra[@]}"
done
```

采样阶段的输入是合成采购订单。第一个动作选择要查询的供应商，工具返回单价与费用。第二个动作决定是否购买。预算内购买得 1 分，超预算购买得 −1 分，放弃合适报价得 −0.5 分，拒绝超预算报价得 0 分。两轮均只允许 A/B 两个词元。训练按照采样温度和相同的两个合法动作计算对数概率。

每个种子使用同一份已录制数据和相同的初始化。8 个订单各有 8 条独立轨迹，组内用 RLOO 计算优势，两次动作共享该局的优势。训练时，每次调用分别保留自己的输入、路由和采样 logp。两张卡执行 48 层完整前向和 LoRA 反向，使用 Twinkle 的 `attach_features`、模板、`compute_advantages` 和 `GRPOLoss`。模型由 Transformers 和 PEFT 驱动。默认运行八次参数更新。

## 读数

- `original.jsonl` 记录原分支的原生采样结果组装路径。
- `callback.jsonl` 在原生采样返回后，尽早把 Python 列表转换回原始类型的数组，对应调用方可以实施的公开组合。
- `compact.jsonl` 直接使用候选分支返回的数组。
- `original_repeat.jsonl` 供附加的原版复跑核对。

每步输出组号、平均终局奖励、损失、梯度范数、LoRA 参数 SHA-256、结果组装耗时 `attach_s`、优化耗时 `train_s` 和两者合计 `step_s`。权重摘要在计时结束后计算。各组使用同一份轨迹，主指标为完成相同训练工作量的墙钟耗时。模型加载和 vLLM 的采样时间分别计量，训练计时从轨迹组装开始。采样器输出的三维整数数组在 HTTP 返回边界转换为 JSON 列表。原生调用方若要修改其中的值，应按普通数组的所有权规则先复制。

## A3 实测结果

基线提交为 `5922a215cebb882f1c87abd0cf7cc100505825cf`。训练端使用两张 64 GiB Ascend 910 芯片，完整 Qwen3-30B-A3B 的 48 层均参与计算。每个种子、每个对照各训练 64 局、128 个动作、8 个优化步。以下耗时包含首步编译，三个种子的运行顺序依次轮换，使每个实现各有一次首先运行。

| 种子 | 原版（秒） | 公开回调（秒） | 紧凑路由（秒） |
|---:|---:|---:|---:|
| 716 | 67.49 | 66.48 | 53.01 |
| 717 | 67.82 | 61.55 | 38.44 |
| 718 | 70.08 | 74.75 | 44.77 |
| **合计** | **205.39** | **202.78** | **136.22** |

在同一批 64 局固定轨迹上使用三个种子回放，训练总耗时比原版减少 33.7%，吞吐提高约 50.8%。相对公开回调，训练耗时减少 32.8%。排除每个种子各臂的第一步后，耗时依次为 179.47、178.01 和 117.95 秒。训练集最初的两轮采样合计 4.35 秒，三臂共同使用该份采样。上述训练计时覆盖固定轨迹的重放与参数更新。

每个种子的 8 个组中有 6 个产生了非零梯度。三臂在每一步的奖励、损失、梯度范数与 LoRA 权重摘要完全一致。种子 717 的原版重复运行也逐步一致。曲线中的累计时间阴影表示三个种子的最小值和最大值，另外三幅图按种子绘制。完整的 80 条记录包含 72 个主对照优化步和 8 个原版复跑步。[逐步记录](a3_steps.jsonl)

![双卡 48 层路由重放训练曲线](a3_curves.png)

本例使用两种合法动作、固定的训练轨迹及顺序执行的数据组装和优化。训练时每轮读取该调用自己的专家路由，并保留第二轮实际看到的工具观测。业务回报由采样数据确定。公开结果支持这套负载下的原生训练性能改善，其他序列长度、服务并行度和采样器需分别计量。
