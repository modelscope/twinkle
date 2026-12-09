# 构建损失

损失（`twinkle.loss.Loss`）把模型 forward 的输入与输出算成一个标量，交给 `backward`。它是一个带 `__call__` 的类而不是函数，因为除了算损失，还要向模型声明自己需要 forward 产出哪些字段、microbatch 之间如何缩放。

## 基类

```python
class Loss:
    require_logits = False    # 需要 outputs['logits']（整词表）
    require_entropy = False   # 需要 outputs['entropies']
    require_logps = True      # 需要 outputs['logps']（每个位置目标 token 的 log 概率）
    require_values = False    # 需要 outputs['values']
    fused_lm_head = False     # 用 lm_head + hidden states 融合计算，不物化 logits（Liger 融合损失）

    def __call__(self, inputs: InputFeature, outputs: ModelOutput, **kwargs) -> LossOutput: ...
    def validate_inputs(self, inputs, **kwargs) -> None: ...        # forward 之前校验 batch，不合法直接抛错
    def micro_batch_scale(self, inputs, indices) -> float: ...      # 这个 microbatch 的损失乘以多少
    def micro_batch_kwargs(self, kwargs, indices, batch_size): ... # 把按样本对齐的 kwargs 切到同一个 microbatch
    def batch_normalizer(self, inputs): ...                         # 整个 batch 的归一化分母，None 表示按 mean 归约
```

forward 按 `require_*` 决定算什么：默认只 gather 目标 token 的 logps，不物化整词表 logits（省显存）；`require_logits=True` 时才产出 logits。`require_entropy` 用于熵奖励或熵过滤。

`__call__` 返回 `LossOutput`，三个键：`loss`（标量）、`num_tokens`（`reduction='sum'` 时的有效 token 数，用于把梯度归一化成逐 token 平均）、`channel_loss`（可选，`{channel: [loss_sum, token_count]}`，供 `LossMetric` 分组统计）。

## 挂载到模型

```python
model.set_loss('GRPOLoss', epsilon=0.2)          # 按名称
model.set_loss(GRPOLoss, epsilon=0.2)             # 传类
model.set_loss(GRPOLoss(epsilon=0.2))              # 传实例
model.set_loss('ms://my_group/my_loss')            # Hub 上的插件，见 Plugin
model.set_loss(GKDLoss, loss_key='distill', beta=0.5)   # 多损失时按键注册
```

名称来自 `twinkle.loss.torch_loss_mapping`，多余的关键字参数传给构造函数。不带 `loss_key` 的 `set_loss` 是主损失，会清掉之前按键注册的其他损失；`adapter_name` 指定挂到哪个优化器组。

## 梯度累积下的归一化

`forward_backward` 把一个 batch 切成若干 microbatch，每个 microbatch 各算一次损失再 backward，所以损失必须告诉模型怎么把 microbatch 损失拼回 batch 损失：

- `reduction='sum'`：损失返回 token 求和与 `num_tokens`。`batch_normalizer` 返回整个 batch 的有效 token 数，模型在 DP 组上 all_reduce 得到全局 token 数，每个 microbatch 的损失按 `loss_weight × dp_world_size / 全局 token 数` 缩放，梯度累加后等于全局逐 token 平均。`micro_batch_scale` 返回 1。
- `reduction='mean'`：损失返回本 microbatch 的均值，`num_tokens=0`、`batch_normalizer` 返回 `None`。`micro_batch_scale` 返回该 microbatch 的 token 数占整个 batch 的比例，拼起来仍是按 token 加权的平均。
- 不支持切 microbatch 的损失，`micro_batch_scale` 默认抛 `NotImplementedError`。

这些钩子由 `micro_batch_kwargs` 配合：`old_logps`、`advantages` 等按样本对齐的 forward 关键字参数随样本一起切到同一个 microbatch，控制用的标量不切。

## 多损失叠加

同一个 forward 要优化多个目标时（如主损失 + 蒸馏项），先按键注册：

```python
model.set_loss(GRPOLoss, epsilon=0.2)
model.set_loss(GKDLoss, loss_key='distill', beta=0.5)
model.forward_backward(inputs, loss_key='distill', loss_weight=0.1, finalize_gradients=False, **kw)
model.forward_backward(inputs, loss_weight=1.0, finalize_gradients=True, **kw)   # 主损失收尾
```

`finalize_gradients=False` 的那次只累积梯度、不同步、不推进 step；最后一次 `True` 时按各损失的 `loss_weight` 与全局 token 数归一化后同步梯度。两段式调用中每段都按全局归一化，所以各 microbatch 的 token 数不必对齐。

## 损失一览

| 家族 | 损失 | 页面 |
|---|---|---|
| 监督训练 | `CrossEntropyLoss`、`ChannelLoss`、`ChunkedCrossEntropyLoss`、`LigerFusedLinearCrossEntropyLoss`、`MSELoss` | [交叉熵](CrossEntropy.md)、[分块交叉熵](ChunkedCrossEntropy.md)、[MSE 损失](MSELoss.md)、[融合与分组损失](Fused-and-Grouped-Loss.md) |
| 策略梯度 | `GRPOLoss`、`PPOLoss`、`GSPOLoss`、`CISPOLoss`、`DISLoss`、`BNPOLoss`、`DRGRPOLoss`、`SAPOLoss`、`REALLoss`、`GPGLoss`、`DROLoss`、`GeoMeanLoss`、`DPPOTVLoss`、`DPPOKLLoss`、`ClipCovLoss`、`KLCovLoss`、`LigerFusedLinearGRPOLoss` | [GRPO 损失](GRPOLoss.md)、[策略梯度变体](Policy-Gradient-Variants.md)、[融合与分组损失](Fused-and-Grouped-Loss.md) |
| 偏好优化 | `DPOLoss`、`KTOLoss`、`SimPOLoss`、`CPOLoss`、`ORPOLoss` | [DPO 损失](DPOLoss.md) |
| 蒸馏 | `GKDLoss`、`OPSDLoss` | [GKD 损失](GKDLoss.md)、[蒸馏损失](Distillation-Loss.md) |
| 嵌入 | `InfonceLoss`、`CosineSimilarityLoss`、`ContrastiveLoss`、`OnlineContrastiveLoss` | [InfoNCE 损失](InfoNCELoss.md)、[嵌入损失变体](Embedding-Loss-Variants.md) |
| 排序 / 分类 / 打分 | `PointwiseRerankerLoss`、`ListwiseRerankerLoss`、`SeqClsLoss`、`RewardLoss`、`PPOValueLoss` | [排序与分类损失](Ranking-and-Classification-Loss.md) |

Teacher 打分由 `twinkle.teacher` 在 GKD 与 GRPO 目标间共用，见[Teacher 打分组件](Distillation-Loss.md)。
