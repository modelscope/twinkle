# ARQ-PPO

ARQ-PPO 面向单轨迹、多轮工具调用的 Agentic RL。它不使用组相对奖励，也不创建独立 critic，而是让同一个 causal LM head 同时产生三类输出：

- 普通词表上的策略 logits；
- 每个 assistant action 开始前的状态价值 `V(s_t)`；
- 每个 assistant action 结束后的动作价值 `Q(s_t, a_t)`。

对应实现位于：

- `src/twinkle/arq.py`：值词元、turn 边界、共享 LM-head 的 V/Q 读数；
- `src/twinkle/advantage/arq_ppo.py`：turn-level GAE、V/Q target；
- `src/twinkle/loss/arq_ppo.py`：policy、V、Q 联合损失。
- `src/twinkle/arq_ppo.py`：普通用户的高层配置与训练入口。

## 快速开始

普通用户只需要一次 `attach`。它会解析值词元、添加带可训练 LM head 的 LoRA、
构造 loss/advantage、设置 `padding_free=False`，并封装采样参数、旧 V/Q 前向和
PPO update：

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

用户不再需要手动：

- 把 `positive_token_id/negative_token_id/reward_max` 重复传给 loss 和 advantage；
- 单独调用 `add_lora()` 或 `configure_policy()`；
- 单独调用 `forward_only(..., output_fields=('arq_v_values', 'arq_q_values'))`；
- 手动执行 `ARQPPOAdvantage` 或 `forward_backward`；
- 记住 LoRA 的 `modules_to_save=['lm_head']`；
- 为 vLLM 手写 `tie_word_embeddings=False`。

高级实验仍可直接使用 `ARQPPOConfig`、`ARQConfig`、`ARQPPOLoss` 和
`ARQPPOAdvantage`；所有 PPO/GAE/V-Q 超参数都保留。

例如需要调整 GAE、KL、V/Q 权重和 value clipping 时：

```python
from twinkle import ARQPPOConfig, ARQPPOTrainer

config = ARQPPOConfig.from_tokenizer(
    tokenizer,
    positive_token='<|vision_start|>',
    negative_token='<|vision_end|>',
    reward_max=2.0,
    gamma=0.99,
    gae_lambda=0.90,
    beta=0.01,
    epsilon=0.20,
    epsilon_high=0.28,
    cliprange_value=0.15,
    vf_coef=0.5,
    q_loss_coef=0.5,
)
trainer = ARQPPOTrainer(config)
trainer.configure_policy(policy)
```

## 算法语义

把第 `t` 个 assistant turn 记为 `a_t`，把工具执行或环境转移后得到的 turn reward 记为 `r_t`，终止标记记为 `d_t`。

```text
delta_t = r_t + gamma * (1 - d_t) * V(s_{t+1}) - V(s_t)
A_t     = delta_t + gamma * lambda * (1 - d_t) * A_{t+1}
V*_t    = V(s_t) + A_t
Q*_t    = r_t + gamma * (1 - d_t) * Q(s_{t+1}, a_{t+1})
```

`A_t` 广播到该 turn 的全部策略 token；`V*_t` 和 `Q*_t` 只用于 turn 级价值回归。最后一个 turn 吸收 rollout 自己记录的 `env` / `check` 奖励以及 driver 提供的 ORM 分数。多工具调用同一 turn 时，reward 求和，done 取逻辑或。

## 值词元读数

`ARQConfig` 从 tokenizer 中解析两个互不相同、且不属于 BOS/EOS/PAD 或 chat-template 定界符的单词元：

```python
from twinkle.arq import ARQConfig

arq = ARQConfig.from_tokenizer(
    tokenizer,
    positive_token='<|vision_start|>',
    negative_token='<|vision_end|>',
)
```

两个词元在采样时被压制，不进入策略动作空间。给定 LM-head 在同一个 hidden state 上的两个 logit，有界读数定义为：

```text
value = reward_max * tanh((logit_positive - logit_negative) / value_temperature)
```

`V` 读取 action 开始前一个位置的 hidden state，`Q` 读取 action 最后一个 token 的 hidden state。实际实现只投影这两个 LM-head 行，不物化完整的 `[batch, sequence, vocab]` 张量。

策略信用默认使用 `policy_advantage='v_gae'`，即 turn-level GAE；Q target
使用 on-policy SARSA TD(0)。高级实验可设置 `policy_advantage='q_minus_v'`，
让 `Q(s_t, a_t) - V(s_t)` 直接进入策略更新，并改用下一状态 V 构造 Q target。
该选项目前用于 Process-MBPP 对照，完整验证前不作为默认值。

## 高级训练接口

需要替换其中一个阶段时，可以直接使用底层对象。以下代码展示的是低层路径，
不是普通用户的默认路径。

先读取旧 policy 的 turn 级 V/Q：

```python
value_out = policy.forward_only(
    inputs=trajectories,
    output_frame='response',
    output_fields=('arq_v_values', 'arq_q_values'),
)
```

再计算 ARQ target：

```python
from twinkle.advantage import ARQPPOAdvantage

advantage = ARQPPOAdvantage(gamma=1.0, gae_lambda=0.95, normalize=True)
trajectories, summary = advantage(
    trajectories,
    scores=score_rows,
    value_out=value_out,
)
```

模型损失注册名为 `arq_ppo`，类名为 `ARQPPOLoss`（别名 `AutoregressiveQPPOLoss`）：

```python
policy.set_loss(
    'ARQPPOLoss',
    positive_token_id=arq.positive_token_id,
    negative_token_id=arq.negative_token_id,
    value_temperature=arq.value_temperature,
    reward_max=arq.reward_max,
    vf_coef=1.0,
    q_loss_coef=1.0,
)
```

联合目标包含 PPO policy loss、裁剪后的 V 回归、裁剪后的 Q 回归，以及可选的 reference KL 和 entropy。policy、V、Q 在一次 backward 中更新。

## 与现有 PPO/GAE 的区别

Twinkle 已有 token 级 `GAEAdvantage`、`PPOLoss`、`PPOValueLoss` 和独立 value model。它们可以由用户手工组合成 actor-critic 流程，但不具备以下 turn 语义：

- 每个 assistant action 一个 V/Q 边界，而不是每个 token 一个 value；
- 同一个 LM head 的两个值词元行，而不是独立 critic 模型；
- 工具调用的 turn reward/done 聚合；
- `segment_policy='collect'` 时只计一次的 episode 终局奖励；
- token 广播优势与 turn 级 V/Q target 的联合写入。

因此 ARQ-PPO 不是现有 PPO 参数的重新排列，而是新的 turn 级 V/Q 训练契约。

## 与 GRPO / token-level PPO 的 A3 对照

ARQ-PPO 的主 baseline 是 GRPO，机制对照是 token-level actor-critic PPO。
Frozen Base 只作为固定评测的 sanity reference，不作为训练 baseline。

三组实验均使用 `Qwen3-0.6B`、同一 CountingEnv、同一 LoRA target、固定 16 条评测集，
每轮 rollout 4 条轨迹并执行两次 optimizer epoch，共 50 轮 rollout / 100 次更新：

| 方法 | 训练后成功率 | 平均 reward | 平均 turn | 无效工具率 |
|---|---:|---:|---:|---:|
| GRPO | 0/16 | -0.10 | 2.0 | 0% |
| token-level PPO | 0/16 | -0.30 | 2.0 | 100% |
| ARQ-PPO | **4/16** | **+0.20** | 3.0 | **0%** |

GRPO 在该环境中稳定学成提前结束，组内 reward 最终完全一致，
`zero_advantage_rows=100%`；token-level PPO 稳定学成两次无效调用后结束。
ARQ-PPO 保留必要的多轮工具行为并把无效工具率降到零，在同一轨迹预算下得到
唯一非零的成功率。

token-level PPO 受双卡限制，训练时使用 colocated `TransformersSampler`，训练后
adapter 再通过同一 vLLM evaluator 重测；结果与训练内评测一致。

## 边界与当前限制

- 当前版本要求带 padding 的 `[batch, sequence]` 输入，即 `InputProcessor(padding_free=False)`；
- 当前版本不支持 sequence parallel / context parallel 下的 turn 边界读数；
- `num_samples` 固定为单轨迹，算法不依赖 group-relative baseline；
- 两个值词元必须由目标 tokenizer 解析为单 token；
- LoRA 示例通过 `modules_to_save=["lm_head"]` 保留独立可训练的 LM head；vLLM 端将
  `tie_word_embeddings` 覆盖为 `false`，并把训练后的 `lm_head.weight` 作为 base-weight
  更新单独加载；
- 独立 vLLM sampler 支持双卡 FSDP2 policy；若由训练模型自身执行 HF `generate()`，当前
  FSDP2 包装与 generation 的 DTensor 路径仍不兼容，应使用 vLLM sampler，或用
  `cookbook/rl/arq_ppo/smoke_core.py` 验证不带生成器的 ARQ 核心训练闭环；
- 多段 episode 必须把同一 episode 的 collected segments 放在同一个 advantage batch 中，才能得到跨 segment 的完整 GAE。

配套可运行示例和指标文件说明见 `cookbook/rl/arq_ppo/README.md`。
