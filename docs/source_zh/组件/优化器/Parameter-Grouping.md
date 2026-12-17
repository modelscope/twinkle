# 参数分组

`set_optimizer` 默认按“是否 bias / 一维参数”把可训练参数分成 weight decay 与 no-decay 两组，两组共用同一个学习率。需要按模块设置不同学习率或 weight decay（多模态模型的视觉塔用更小的学习率，LoRA+ 给 `lora_B` 更大的学习率）时，传 `param_groups_spec`：

```python
model.set_optimizer(
    'AdamW',
    lr=1e-4,
    param_groups_spec=[
        {'match': {'tower': 'vision_tower'}, 'lr': 1e-5},
        {'match': {'name': '*lora_B*'}, 'lr_mult': 16},
    ],
)
```

规则是有序列表，第一条命中的规则生效：

```python
{
  'match': {                    # 出现的键之间取 AND
      'tower': 'vision_tower',  # 模块角色，由后端解析为参数名前缀
      'name': '*lora_B*',       # fnmatch 通配，匹配逻辑参数名；也可传列表，列表内取 OR
      'ndim': 1,                # 参数维度
      'module_type': 'Embedding',
  },
  'lr': 1e-5,                   # 绝对学习率，与 lr_mult 互斥
  'lr_mult': 2.0,               # 该组基础学习率的倍数
  'weight_decay': 0.0,          # 可选，省略时沿用该组原 decay 类别
}
```

- `tower`：可选 `vision_tower`，`aligner`，`language_model`。Transformers 后端从模型的 `ModelArch` 解析各角色对应的参数名前缀，Megatron 后端从 `visual._vision_tower` 与 `_aligner` 解析。aligner 的前缀嵌套在视觉塔前缀之下，`aligner` 规则要放在 `vision_tower` 规则之前才会命中。
- `name`：对逻辑参数名的通配匹配，LoRA 参数名形如 `...lora_A.default.weight`。
- `ndim` / `module_type`：按参数维度与所在模块类型过滤。`module_type` 在 Transformers 后端按 `torch.nn.<module_type>` 对参数所属模块做 isinstance（LoRA 参数取被包裹的模块），不是 torch.nn 类时报错；Megatron 后端只支持 `'Embedding'`，用 mcore 的 `is_embedding_or_output_parameter` 标记判定，其他取值报错。

规则在两个后端上都先做校验：`match` 必须是非空 dict 且键限于上述四个，`lr` 与 `lr_mult` 互斥，且一条规则必须改动 lr 或 weight_decay 之一，否则报错。

匹配在 worker 侧对真实参数执行，driver 只传规则数据，所以该配置可以跨 Ray 边界生效。Transformers 后端把 decay / no-decay 组按规则拆成子组，每组保留 `param_names`（checkpoint 依赖它）；Megatron 后端把每条规则翻译成 mcore 的 `{ParamKey: ParamGroupOverride}` 条目并叠加在标准 bias / wd-skip 默认值之上，mcore 对每个参数合并所有命中的条目，因此每条规则只在该参数首个命中时生效，以复现 first-match-wins。

`param_groups_spec` 在 `galore_config` 与 `muon_config` 重塑参数组之前应用，按塔设置学习率或 LoRA+ 的规则先拥有其参数。
