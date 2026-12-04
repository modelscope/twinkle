# 多段 Agent 轨迹的采样窗口

一个工具调用 episode 在上下文压缩后可以交付多条训练行。`StreamingDriver` 按 episode 投递采样任务，按训练行凑够 `batch_size`。当一组就能填满一批时，按整批行数释放采样名额会让采样器跑得越来越远。下一次同步权重后，已经完成的轨迹会过期，部分组还会耗尽补采预算。

修复位于驱动的准入处。驱动用已有的 `batch_size`、`sync_interval` 和 `max_staleness` 计算窗口，再扣除正在执行、已经就绪和已交付待确认的组成员数。缺员补采继续占用原成员名额。每个组完整交付。checkpoint 的批中断点使用本次交付的实际行数，覆盖单组超过 `batch_size` 的情形。

## 在昇腾上复现

准备已配置 CANN、PyTorch、torch_npu、Transformers、PEFT 和 Twinkle 的环境，在本机可读的位置放置 `Qwen3-4B-Instruct-2507`。从仓库根目录执行以下命令。测试使用一张 64 GiB 昇腾卡，在同一卡上放置训练和采样模型。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python cookbook/rl/async_rl/admission_window/train_window.py \
  --model /path/to/Qwen3-4B-Instruct-2507 --seed 716 \
  --batch 8 --steps 12 --epochs 4 --out /tmp/twinkle-window-716
```

用同一个脚本分别指向基线及修复版本的 `src`，分别指定输出目录，再以种子 `2719`、`4331` 重复。`curve.json` 记录每批的组、实际动作行、奖励、四次优化的损失和梯度范数、策略版本核验以及设备峰值分配。`adapter/` 是本次训练保存的 LoRA 权重。

## 负载与计时

每局中，模型在四个寄存器间选择读取操作，环境返回所选位置的数据，最后模型报告末次读值。长短任务分别生成 5 行或 2 行。每行有一个受限动作，其余位置是上下文。每个提示独立采样两个成员，按同组终局奖励计算优势。采样模型使用真实 Qwen3-4B 前向，训练模型采用秩 4 的 LoRA 和 Twinkle `GRPOLoss`。每批优化四次并同步权重。脚本使用轻量本地环境适配器分段交付，训练走原生 `StreamingDriver`。这一负载用于测量采样调度，未评测开放式工具任务成功率。

主指标为**已交付训练动作数 ÷ 包含清空采样队列的墙钟秒数**。每行只计一次，四次优化共享这些行。该指标包含零优势组。时间包含在线采样、反传、优化、同步和收尾，模型加载和保存单独发生。两臂的优化器步数相同。异步调度会改变交付的任务及成员数，因此额外报告训练局数和采样总局数。

| 三个种子合计，各 36 批、144 次优化 | 基线 `1f8bbb63` | 修复 `45de1f54` |
|---|---:|---:|
| 训练动作数 | 312 | 346 |
| 墙钟时间（秒） | 185.14 | 77.17 |
| 训练动作/秒 | 1.69 | 4.48 |
| 已交付训练局数 | 120 | 98 |
| 已交付训练局/秒 | 0.65 | 1.27 |
| 实际采样局数（含清空队列） | 798 | 288 |
| 驱动发现的过期局数 | 660 | 174 |
| 驱动丢弃的组数 | 96 | 12 |
| 非零梯度训练批 | 16 | 12 |
| 检出采样版本不匹配的训练行 | 0 | 0 |

| 种子 | 基线秒 | 修复秒 | 基线动作 | 修复动作 |
|---|---:|---:|---:|---:|
| 716 | 61.43 | 27.03 | 104 | 116 |
| 2719 | 61.92 | 25.08 | 104 | 116 |
| 4331 | 61.79 | 25.06 | 104 | 114 |

主对照在同一块 A3 板卡的两个芯片上分别运行。种子 716 交换芯片后，基线耗时 64.44 秒，修复耗时 25.74 秒。性能收益随每局分段数、权重同步频率及采样与训练的速度差变化。各批按当时实际完成的组交付，不能把奖励差解释为模型质量提升。

![按批记录的训练曲线](results/training-curve.svg)

完整的逐批训练与调度计数在 [measurements.csv](results/measurements.csv)。三种子的全部 288 个优化子步在 [training-steps.csv](results/training-steps.csv)。