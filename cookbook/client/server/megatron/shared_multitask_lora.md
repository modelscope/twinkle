# 多任务 LoRA 三机验收

四个通用 trainer 各有三个共享 LoRA 槽位。通用底座的 YAML 省略 `task_type`，原有调用默认走 causal LM。Twinkle 原生 SDK 在创建 adapter 时传入 `task`，分类另外传 `num_labels`，上限默认为 100。每个会话自行设置任务对应的 loss，并在训练请求里传同一个 `task`。两个官方 0.6B 模型继续使用各自的权重、加载配置与训练入口。

## 准备候选

1. 以含多任务槽位与分类头恢复修复的 Git 提交构建候选。使用同一份源码的 `twinkle-kit`、`twinkle-server` 和原生 SDK。服务入口为 `python -m twinkle_server`。从旧版 NAS 发布切换时，先核对启动器使用该入口，并确保发布制品含 `twinkle_cs/server`。
2. 从 [三机配置](server_config_h20_3x8.yaml) 渲染实际 YAML，训练和采样使用固定的模型 snapshot。保留目标部署的 Redis 前缀、共享 checkpoint 目录和已有配额策略。在目标镜像运行 `python -m twinkle_server check-config --config <rendered.yaml>`，并回读三个 Rank 的镜像、源码 SHA、模型 ID 和权重 revision。
3. 预检 35B 配置中的 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)。在目标镜像用固定 snapshot 确认 Transformers 能读取 `qwen4_moe`、mcore-bridge 能构造该架构的训练模型、vLLM 能初始化对应 sampler。35B 是常驻部署，整组候选通过预检后再切换。
4. Spectrum 成组部署可用镜像内的 `twinkle-runtime spectrum-group`，在现有私有 GPU 环境配置中将 `TWINKLE_SERVER_CONFIG` 指向已渲染的 YAML。等三个 Rank 入组后，核对 Head 的 `/api/v1/twinkle/healthz/deep` 和模型目录，确认业务就绪后开始验收。

## 运行

在隔离的三机验收组上按下表逐个运行。验收时该 trainer 的三个槽位应为空。准备两个独立的测试 Token，分别通过 `TWINKLE_SERVER_TOKEN`、`TWINKLE_CAPACITY_PROBE_TOKEN` 传入，第二个用于探测槽位容量。这样第四个请求可以走到 trainer 的容量检查。

| 模型 | Rank | DP | TP |
| --- | --- | ---: | ---: |
| `Qwen/Qwen3.5-4B` | C | 2 | 1 |
| `Qwen/Qwen3.5-9B` | C | 1 | 2 |
| `Qwen/Qwen3.8-27B` | A | 1 | 4 |
| `Qwen/Qwen4-35B-A3B` | B | 2 | 2 |

在对应 Rank 上，从运行脚本前到结束持续采集显存，保留 UTC 时间戳、GPU UUID、总显存与已用显存。按客户端输出的 `three_adapters_resident` 到 `classification_checkpoint_restored` 时间段统计每卡已用显存的采样峰值，并记录运行前的基线。该值包含同卡进程且受采样周期限制。

```bash
TZ=UTC nvidia-smi --query-gpu=timestamp,uuid,memory.used,memory.total --format=csv -lms 200
```

设置 `TWINKLE_SERVER_URL` 为验收服务地址，从仓库根目录运行 [原生 SDK 示例](../../twinkle/shared_multitask_lora.py)。

```bash
python cookbook/client/twinkle/shared_multitask_lora.py \
  --model Qwen/Qwen3.5-4B --dp-size 2 \
  --snapshot "$MODEL_SNAPSHOT" --model-revision "$MODEL_REVISION" \
  --server-sha "$RUNNING_SERVER_SHA" --verify
```

脚本交错执行三个会话的读出和参数更新，检查输出形状、更新与会话隔离，再核对第四个 adapter 被拒绝、分类 checkpoint 在槽位复用后恢复，以及旧版 causal-LM 调用完成一步训练。记录每个模型的最终结果、各卡显存采样峰值、服务 SHA 和权重 revision。通过后再将该模型及其三个共享训练槽位列入支持说明。
