# ARQ-PPO 单轨迹 Agentic RL 示例

本示例使用 Twinkle 的核心训练链路实现 ARQ-PPO，而不是在 cookbook 中绕开训练语义：

- `src/twinkle/arq.py`：值词元校验、turn/action 边界、共享 LM-head 的 V/Q 读数；
- `src/twinkle/advantage/arq_ppo.py`：turn-level GAE、lambda-return V target、SARSA TD(0) Q target；
- `src/twinkle/loss/arq_ppo.py`：policy、V、Q 联合损失；
- rollout 在 `turn_token_spans` 对应的 assistant action 上记录 reward 和 done；
- 两个值词元在 Transformers、vLLM 和 SGLang 采样路径中均被抑制。

## Process-MBPP 多轮对照

`mbpp_train.py` 复用 Twinkle 现有 MBPP + OpenEnv 代码环境，对 ARQ、GRPO、
独立-critic token-level PPO 使用同一任务、采样 seed、奖励和固定评测协议。
环境任务来自 `opencompass/mbpp`，按官方 task ID 隔离：test `11-510`、
validation `511-600`、train `601-974`；`1-10` 只用于 prompting。
本示例固定用任务 `2/3/4` 构造相同的三-shot 工具示例，不把它们用于训练或评测。

先启动仅监听本机的 OpenEnv 服务，并验证已知正确解：

```bash
sh cookbook/rl/envs/openenv_server/install.sh
HOST=127.0.0.1 PORT=18000 WORKERS=1 MAX_CONCURRENT_ENVS=16 \
  sh cookbook/rl/envs/openenv_server/serve.sh

# 另一个终端；已知正确解必须得到 reward=1.0、pass_rate=1.0。
OPENENV_BASE_URL=http://127.0.0.1:18000 \
  python cookbook/rl/arq_ppo/mbpp_benchmark.py
```

运行一个最小 ARQ smoke：

```bash
OPENENV_BASE_URL=http://127.0.0.1:18000 \
ARQ_ALGORITHM=arq \
ARQ_MODEL_ID='ms://Qwen/Qwen3.5-4B' \
ARQ_MAX_STEPS=2 \
ARQ_EVAL_SIZE=4 \
ARQ_SAVE_STEPS=0 \
python cookbook/rl/arq_ppo/mbpp_train.py
```

`ARQ_ALGORITHM` 可设为 `arq`、`grpo`、`token_ppo` 或 `base`。token-level PPO
需要 policy、critic 两张卡，其余方法默认单卡。三种训练方法共用
`run_python` 和 `submit_solution`；提交即终止，隐藏单测在 episode 结束前评分，
再把同一个终局分数写入最后一个 turn。奖励保持现有示例约定：全通过为 `1.0`，
部分通过为 `0.1 + 0.4 * pass_rate`，未提交为 `0`。报告同时保留 pass@1、
平均单测通过率、提交率、交互轮数、无效工具率和 shaping reward。

过程监督开启时，每次 `run_python` 只执行该题首条公开断言，奖励为公开断言
通过率的增量；其余测试不参与过程奖励，只在提交后用于终局评分。三种方法
共享完全相同的过程与终局奖励，公开断言不会替代隐藏测试。

当前 OpenEnv 后端是 AST 解释器，不是完整 CPython。官方答案抽测 32 条中有 30 条
全通过，因此结果必须标注为“MBPP + OpenEnv AST”，不能与官方真实 Python 后端的
绝对分数直接比较。该限制对三种方法一致；需要完整 Python 语义时应改用 AgentENV。

使用 `q_minus_v` 策略信用运行 Process-MBPP 初步对照：

```bash
# ARQ-1；GRPO 使用 ARQ_ROLLOUTS_PER_TASK=4，PPO-1 使用 1。
OPENENV_BASE_URL=http://127.0.0.1:18000 \
ARQ_ALGORITHM=arq ARQ_VARIANT=q_v ARQ_ROLLOUTS_PER_TASK=1 \
ARQ_MODEL_ID='ms://Qwen/Qwen3.5-4B' \
ARQ_MAX_STEPS=10 ARQ_EVAL_SIZE=16 ARQ_SAVE_STEPS=0 \
python cookbook/rl/arq_ppo/mbpp_train.py
```

2026-12-09 的 A3 初步结果使用 Qwen3.5-4B、三个 seed，每方法每 seed
10 step 和固定 16 条官方 test eval：

| 方法 | 平均 pass@1 | 合计成功 | 总 step 时间 |
|---|---:|---:|---:|
| ARQ-1 | **62.50%** | **30/48** | **972s** |
| GRPO-4 | 58.33% | 28/48 | 3494s |
| PPO-1 | 60.42% | 29/48 | 987s |

ARQ 与 PPO 的 step 时间接近，但 ARQ 只需单卡，PPO 需要 policy、critic
双卡。第三个 seed 上 PPO 最好，因此该表只说明 Process-MBPP 是 ARQ 的
适用环境之一，不构成通用排名；更长训练、更大固定 eval 和资源测量仍需单独验证。

该初步表保留最早 `reward_max=1` 的历史配置。后续校准发现过程奖励可为负，
因此新实验按完整轨迹契约设置 `reward_max=MAX_TURNS+1`，覆盖每 turn 的正负
过程增量和终局奖励，并让 `value_temperature` 使用相同尺度，避免放大初始
readout 和回归梯度；新旧配置不混算。

长训练可同时启用固定 64 条 test eval 和 20 个 validation 状态、每状态
3 条 continuation 的 Q/V 校准：

```bash
OPENENV_BASE_URL=http://127.0.0.1:18000 \
ARQ_ALGORITHM=arq ARQ_VARIANT=q_v ARQ_ROLLOUTS_PER_TASK=1 \
ARQ_MODEL_ID='ms://Qwen/Qwen3.5-4B' \
ARQ_MAX_STEPS=100 ARQ_EVAL_SIZE=64 ARQ_SAVE_STEPS=0 ARQ_SAVE_FINAL=0 \
ARQ_CALIBRATION_SIZE=20 ARQ_CALIBRATION_BRANCHES=3 \
ARQ_CALIBRATION_PATH='mbpp-arq-calibration.json' \
ARQ_MBPP_METRICS_PATH='mbpp-arq-metrics.jsonl' \
python cookbook/rl/arq_ppo/mbpp_train.py
```

校准不回传梯度。它比较首个 turn 的 Q/V 与实际 continuation return，输出
Spearman 相关、MAE、bias、最优 continuation 命中率和 regret；`out_of_range_returns`
必须为 0。train、validation、test 使用官方互斥 split，校准集不会进入训练或固定评测。

## 普通用户最短路径

默认路径只需要 `attach -> sampling_params -> train` 三步。它统一处理值词元、
loss、advantage、processor、LoRA 输出头、采样屏蔽和一次完整 ARQ update：

```python
from twinkle import ARQPPOTrainer

arq = ARQPPOTrainer.attach(
    policy,
    tokenizer,
    positive_token='<|vision_start|>',
    negative_token='<|vision_end|>',
    reward_max=2.0,
    lora_targets=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
)

sampling_params = arq.sampling_params(max_tokens=96, temperature=0.8)
update = arq.train(trajectories, epochs=2, micro_batch_size=1)
```

只有需要替换 advantage、loss、值词元读数或更新循环时，才进入后文的底层接口。

## 算法语义

对第 `t` 个 assistant action 的输入区间 `[start, end)`：

- `V(s_t)` 读取 `start - 1` 的 hidden state；
- policy 用 `[start - 1, end - 1)` 的 hidden state 预测 action token；
- `Q(s_t, a_t)` 读取 `end - 1`，即 action 最后一个 token 消费完之后的 hidden state；
- V target 来自 turn-level lambda return；
- Q target 来自 on-policy SARSA TD(0)；
- policy advantage 来自 turn-level GAE，并广播到该 action 的所有 token。

默认 `policy_advantage='v_gae'` 保持以上语义。实验可设置
`ARQ_VARIANT=q_v`，改用 `Q(s_t, a_t) - V(s_t)` 作为策略信用，并用下一状态
`V(s_{t+1})` 构造 Q bootstrap target；该选项不会改变普通用户的默认路径。

本版固定使用单轨迹、`num_samples=1`，不依赖 group-relative reward，也不创建独立 critic。

示例通过 `get_template_for_model()` 选择模板：`Qwen3.5` 等新架构使用 `Qwen3_5Template`，
普通因果语言模型（例如 `Qwen3-0.6B`）使用基础 `Template`。

## 占位值词元

ARQ 需要两个不会出现在正常文本 action 中的单 token 词元。它们只用于在 LM head 上读取两个 logit：

- 正词元；
- 负词元。

默认使用 Qwen 文本任务中不会生成的 `<|vision_start|>` 和 `<|vision_end|>`。不同模型或 tokenizer 可通过环境变量覆盖：

```bash
export ARQ_POSITIVE_TOKEN='<|vision_start|>'
export ARQ_NEGATIVE_TOKEN='<|vision_end|>'
```

启动时会检查：

- 每个词元必须恰好编码成一个 token；
- 两个 token id 必须不同；
- 不能使用 BOS、EOS、PAD 或 chat-template 定界符；
- 采样时必须同时屏蔽两个值词元；
- policy target 中不能出现这两个 token。

## 运行

默认使用 1 个 policy 设备、1 个 sampler 设备，适合先在两张可空闲加速卡上做最小验证：

```bash
cd /path/to/twinkle
bash cookbook/rl/arq_ppo/arq_ppo.sh
```

常用配置：

```bash
export ARQ_MODEL_ID='ms://Qwen/Qwen3-0.6B'
export ARQ_POLICY_DEVICES=1
export ARQ_FSDP_SIZE=1
export ARQ_SAMPLER_DEVICES=1
export ARQ_BATCH_PROMPTS=4
export ARQ_MAX_TURNS=8
export ARQ_MAX_NEW_TOKENS=96
export ARQ_MAX_LENGTH=2048
export ARQ_MAX_STEPS=50
export ARQ_PPO_EPOCHS=2
export ARQ_MICRO_BATCH_SIZE=1
export ARQ_SAMPLER_BACKEND='vllm'  # 或 transformers
export ARQ_SEED=42
export ARQ_EVAL_SIZE=8
export ARQ_EVAL_SEED=20261206
export ARQ_VLLM_MEMORY_UTILIZATION=0.65
export ARQ_METRICS_PATH='arq-ppo-metrics.jsonl'
```

若设备更多，需要同时调整 `ARQ_POLICY_DEVICES`、`ARQ_BATCH_PROMPTS`，并保证每个 policy data-parallel rank 至少得到一条有效轨迹。
将 `ARQ_FSDP_SIZE` 设为大于 1 可启用 FSDP2；该值必须整除 `ARQ_POLICY_DEVICES`。
完整训练建议搭配独立 vLLM sampler。若使用 `ARQ_SAMPLER_BACKEND=transformers`，当前
FSDP2 模型直接执行 HF `generate()` 会遇到 DTensor/普通 tensor 混用错误；此时可用下文
的 `smoke_core.py` 验证 ARQ forward/backward 核心路径。

若环境没有 vLLM，可让 policy 自己的 `generate()` 直接采样：

```bash
ARQ_SAMPLER_BACKEND=transformers ARQ_POLICY_DEVICES=1 bash cookbook/rl/arq_ppo/arq_ppo.sh
```

该模式不需要额外 sampler 设备，适合单卡链路验证；正式吞吐对比仍建议使用独立 vLLM sampler。

双卡 FSDP2 的 ARQ 核心闭环可单独用无 sampler smoke 验证：

```bash
ARQ_SMOKE_WORLD_SIZE=2 \
ARQ_SMOKE_FSDP_SIZE=2 \
ARQ_SMOKE_SAVE_CHECKPOINT=1 \
python cookbook/rl/arq_ppo/smoke_core.py
```

该脚本覆盖 turn-level V/Q forward、联合 loss/backward、optimizer step 和
LoRA 输出头 checkpoint 保存/重新加载，不覆盖 HF `generate()` 在 FSDP2 下的采样限制。

## 训练闭环

每个训练 step 执行：

1. `MultiTurnRollout` 采样单条 episode；
2. `CountingEnv` 在每次 `adjust` 工具调用后返回 turn reward/done；
3. `policy.forward_only(..., output_fields=('arq_v_values', 'arq_q_values'))` 读取旧 policy 的 turn-level V/Q；
4. `ARQPPOAdvantage` 写入 `arq_old_v_values`、`arq_old_q_values`、V/Q target 和 token advantage；
5. `policy.forward_backward(..., temperature=...)` 在一次 backward 中联合更新 policy/V/Q；
6. 每个 step 的奖励、turn 数、loss 和耗时写入 `ARQ_METRICS_PATH`；
7. checkpoint 保存到 `arq-ppo-checkpoint-*`。

上述第 3 到第 5 步已经由 `arq.train_batch()` 封装；只有高级实验才需要单独调用
`forward_only()`、`ARQPPOAdvantage` 和 `forward_backward()`。

## 非饱和 benchmark

示例任务不是一回合即可完成的简单算术：

- `start` 与 `target` 的距离固定为 6-10；
- 每次 `adjust` 只允许 `delta in [-2, 2]`，因此成功轨迹至少需要 3 个工具回合；
- 训练集由 `ARQ_SEED` 和 step 确定，同一配置可复现；
- 评测集由 `ARQ_EVAL_SEED` 固定，不会混入训练样本；
- 运行开始先评测 base，训练结束后再评测同一固定集合。

`ARQ_METRICS_PATH` 同时包含两类记录：

- `event=eval`：base/trained 的 `success_rate`、`mean_turns`、`mean_reward`、`invalid_tool_rate`；
- 训练记录：advantage、V/Q target、loss、step 墙钟和值词元命中数。

## 最小验收

建议先跑 50 step 验证完整链路，再扩大训练量。记录以下指标：

- 平均 episode reward；
- 平均交互 turn 数；
- 成功率；
- 每 optimizer step 墙钟；
- 峰值显存/HBM；
- V/Q target MSE；
- policy clip fraction。

## 三种训练方法对照

ARQ-PPO 的主 baseline 是 GRPO；token-level PPO 是独立的 actor-critic 机制对照。
未训练的 base model 只作为 Frozen Base reference，不作为训练 baseline。

实验固定以下条件：

- 模型、CountingEnv、prompt 生成函数和 `ARQ_EVAL_SEED=20261206` 的 16 条评测集相同；
- 模型为 `Qwen3-0.6B`，LoRA rank `8`、target modules 相同，并都训练 `lm_head`；
- 每轮 rollout 固定 4 条轨迹，执行 `ARQ_PPO_EPOCHS=2`，共 50 轮 rollout / 100 次 optimizer update；
- ARQ-PPO 和 token-level PPO 每轮使用 4 个不同 prompt × 1 条轨迹；
- GRPO 每轮使用 1 个 prompt × 4 个 group samples，这是保持相同轨迹预算的必要展开；
- token-level PPO 使用 1 卡 policy + 1 卡 full-parameter critic；受两卡限制，训练时 policy
  通过 `TransformersSampler(model=policy)` 生成，最终评测再使用同一 vLLM evaluator。

启动三个对照：

```bash
bash cookbook/rl/arq_ppo/arq_ppo.sh
bash cookbook/rl/arq_ppo/baseline_grpo.sh
bash cookbook/rl/arq_ppo/baseline_token_ppo.sh
```

GRPO 目标的完整组检查由 `GRPOAdvantage(num_generations=4)` 执行。环境中没有 ORM，
reward 只从 rollout 记录的 `rewards.env` 读取；没有工具调用的轨迹保持 unscored，
按上游 NaN 契约获得零 advantage，不会伪造成有效分。

token-level PPO 使用 `GAEAdvantage`、`PPOLoss`、`PPOValueLoss` 和
`TransformersValueModel`。默认 `ARQ_TOKEN_PPO_KL_COEF=0`，因此仍需计算 reference
lane 以满足 API 契约，但 reference KL 不进入默认训练目标。

## A3 正式结果

在 Ascend 910 上使用 `Qwen3-0.6B`、单卡 LoRA policy + 单卡 vLLM sampler
完成 ARQ-PPO 的 50 个 rollout / 100 次 optimizer update。配置为：

- `ARQ_BATCH_PROMPTS=4`；
- `ARQ_MAX_TURNS=8`；
- `ARQ_MAX_NEW_TOKENS=96`；
- `ARQ_MAX_LENGTH=2048`；
- `ARQ_PPO_EPOCHS=2`；
- `ARQ_LEARNING_RATE=5e-5`；
- `ARQ_EVAL_SIZE=16`，固定 `ARQ_EVAL_SEED=20261206`。

同一固定评测集上的训练后结果：

| Method | Success | Mean reward | Mean turns | Invalid tool rate |
|---|---:|---:|---:|---:|
| GRPO | 0/16 (0%) | -0.10 | 2.0 | 0% |
| Token-level PPO | 0/16 (0%) | -0.30 | 2.0 | 100% |
| ARQ-PPO | **4/16 (25%)** | **+0.20** | 3.0 | **0%** |

相对 Frozen Base reference 的 `0/16`、`-0.93125`、`4.3125`、`57.97%`，
ARQ-PPO 的成功率提高 `+25` 个百分点，平均 reward 提高 `1.13125`，无效工具调用率
下降 `57.97` 个百分点。该 base 行只用于 sanity check，不参与算法胜负判断。

四张图分别展示一个训练指标。半透明小点表示每个 rollout step 的原始值，
粗线表示最近 5 个 step 的滚动平均：

### 训练成功率

![GRPO, token-level PPO and ARQ-PPO training success rate](assets/arq_ppo_a3_success_rate_50step.png)

### 平均奖励

![GRPO, token-level PPO and ARQ-PPO mean training reward](assets/arq_ppo_a3_mean_reward_50step.png)

### 无效工具调用率

![GRPO, token-level PPO and ARQ-PPO invalid tool-call rate](assets/arq_ppo_a3_invalid_tool_rate_50step.png)

### 平均交互回合数

![GRPO, token-level PPO and ARQ-PPO mean interaction turns](assets/arq_ppo_a3_mean_turns_50step.png)

50 轮 rollout 的平均墙钟与中位数：

| Method | Mean step time | Median step time |
|---|---:|---:|
| GRPO | 10.654 s | 10.173 s |
| Token-level PPO | 36.913 s | 32.576 s |
| ARQ-PPO | 11.183 s | 10.410 s |

训练曲线使用 5-step trailing mean。GRPO 最终稳定在两回合后提前结束，组内 reward
完全相同，`zero_advantage_rows` 到达 `100%`；token-level PPO 最终稳定在两次无效调用后
结束，评测无效工具率为 `100%`。ARQ-PPO 的前 10 轮平均无效工具率为 `27.04%`，
后 10 轮为 `0%`，训练与评测中的值词元泄露均为 `0`，V/Q target 越界次数为 `0`。

Frozen Base reference 可单独重放：

```bash
ARQ_FROZEN_BASE_METRICS_PATH=arq-frozen-base-reference-metrics.jsonl \
python cookbook/rl/arq_ppo/frozen_base_reference.py
```

该脚本使用与 Candidate 相同的 `ARQ_SEED`、prompt 生成公式和 step 顺序，
但不执行 optimizer step。它不进入训练算法折线，也不用于证明训练收益。

本结果来自一个固定 seed 和轻量多轮工具任务。它证明完整训练闭环以及在同一轨迹预算下
相对 GRPO / token-level PPO 的机制收益，不应外推为其他 Agentic 环境上的通用提升。

## FSDP2 验证

双卡 FSDP2 core smoke 在没有 sampler 的情况下完成：

```text
ARQ forward_only -> turn-level V/Q -> advantage -> joint backward
-> optimizer step -> checkpoint save/load
```

观测到两 rank 的 joint loss 均为 `0.7109375`，checkpoint 重新加载结果为
`225 tensors, 0 missing, 0 unexpected`。最终 adapter 包含完整的
`base_model.model.lm_head.weight`，形状为 `151936 x 1024`；该 smoke 的输出头
产生 `144,143,519` 个非零更新，最大绝对变化为 `1.00e-5`。

三方法对照同 seed 正式运行的最终 adapter 同样保留完整输出头：`lm_head.weight`
相对 base 有 `48,731` 个元素发生变化，最大绝对变化为 `1.10e-3`。

完整训练若启用 `ARQ_FSDP_SIZE>1`，policy 与 sampler 应分配独立设备；
当前示例不把 HF `generate()` 直接运行在 FSDP2 policy 上。

## 回归结果

最新基线 `dev-swift-v5@53b316927c` 上的 A3 Linux 定向回归：

- ARQ advantage、loss、readout、sampling、turn ledger、env/tool 聚合：
  `69 passed`；
- tied LM head 持久化、vLLM LoRA/base-weight 分流、状态字典、FSDP2 optimizer
  rebind、NPU IPC：`76 passed`；
- 合计 `145 passed`，无失败。

本地 review 目录保存了指标、完整日志和 FSDP2 smoke 日志。

## LoRA 输出头

ARQ 的 V/Q 读数依赖可训练的 LM head。示例在 LoRA 配置中加入
`modules_to_save=["lm_head"]`，并将 vLLM 的 `tie_word_embeddings` 覆盖为 `false`：

- 训练端保留独立的可训练输出头，初始值与 embedding 相同；
- LoRA-only 同步同时发送 LoRA 矩阵和 `lm_head.weight`；
- vLLM worker 将 `lm_head.weight` 作为 base-weight 更新，LoRA 矩阵仍走 `add_lora()`；
- 采样端不再把训练后的输出头绑回输入 embedding。

与独立 critic PPO 对比时，应固定：

- rollout 数量；
- 训练 token 预算；
- 模型与 LoRA rank；
- 评测环境及随机种子；
- 单 step rollout 预算。

ARQ-PPO 的预期收益来自共享 LM-head、单轨迹和 turn-level V/Q，不应把论文中的资源数据直接当作 Twinkle A3 结果。正式结论必须使用本地 A3 的多随机种子训练曲线和评测表。
