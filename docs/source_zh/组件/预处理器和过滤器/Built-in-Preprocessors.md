# 内置预处理器

Twinkle 提供了一系列内置预处理器，用于常见的数据集格式。每个预处理器将原始数据转换为标准化的 `Trajectory` 对象。

## LLM 预处理器

### CompetitionMathProcessor

转换包含 `problem` 和 `solution` 字段的竞赛数学数据集。

```python
dataset.map('CompetitionMathProcessor')
# 输入: {'problem': '...', 'solution': '...'}
# 输出: 包含用户消息（问题）和助手消息（解答）的 Trajectory
```

### CompetitionMathGRPOProcessor

类似于 CompetitionMathProcessor，但将解答存储在 `user_data` 中，用于 GRPO 奖励计算的真实答案。

```python
dataset.map('CompetitionMathGRPOProcessor')
```

### SelfCognitionProcessor

将模板占位符替换为模型身份信息，用于自我认知训练。

```python
dataset.map('SelfCognitionProcessor', model_name='MyModel', model_author='MyOrg')
```

### AlpacaProcessor

转换 Alpaca 格式数据集，包含 `instruction`、`input` 和 `output` 字段。

```python
dataset.map('AlpacaProcessor')
# 输入: {'instruction': '...', 'input': '...', 'output': '...'}
```

### CountdownProcessor

把 `nums`（可用数字）与 `target`（目标值，取 `response` 或 `target` 字段）拼成"用这些数字凑出目标值"的算术题，只含 system + user 消息，答案由模型在线生成；`target` 与 `nums` 存进 `user_data` 供奖励校验。

```python
dataset.map('CountdownProcessor')
```

### GSM8KProcessor

GSM8K 的 prompt-only 预处理：从 `answer` 的 `#### <数字>` 中提取真实答案存进 `user_data['ground_truth']`，只保留 system + user 消息，解答在线生成。

```python
dataset.map('GSM8KProcessor')
dataset.map('GSM8KProcessor', system='自定义 system', add_assistant=True)   # 附带原答案做 SFT
```

### DAPOMathProcessor

准备 `BytedTsinghua-SIA/DAPO-Math-17k`：`prompt` 是消息列表，`reward_model['ground_truth']` 存进 `user_data`，用于在线 rollout。

```python
dataset.map('DAPOMathProcessor')
```

## DPO 预处理器

### EmojiDPOProcessor

把 `shareAI/DPO-zh-en-emoji` 格式转成偏好对：中文回答为 chosen、英文回答为 rejected，输出 `positive` / `negative` 两列，各是对应的 `Trajectory` 列表（prompt 相同，只差 assistant 回答）。

```python
dataset.map('EmojiDPOProcessor')
# 输入: {'prompt': '...', 'answer_zh': '...', 'answer_en': '...'}
dataset.map('EmojiDPOProcessor', chosen_key='chosen', rejected_key='rejected', system='...')
```

构造参数：`system`（可选 system 提示）、`chosen_key`（默认 `'answer_zh'`）、`rejected_key`（默认 `'answer_en'`）、`prompt_key`（默认 `'prompt'`）。

## 多模态预处理器

### CLEVRProcessor

预处理 CLEVR 视觉推理数据集，支持图像处理。

```python
dataset.map('CLEVRProcessor')
# 输入: {'question': '...', 'answer': '...', 'image': PIL.Image}
# 输出: 包含多模态内容（图像 + 文本）的 Trajectory
```

### OlympiadBenchProcessor

预处理 OlympiadBench 多模态数学/物理问题，支持图像收集和元数据存储。

```python
dataset.map('OlympiadBenchProcessor')
# 处理每个问题的多张图像，将真实答案和元数据存储在 user_data 中
```

> 这些处理器都覆盖 `__call__(rows: Dict[str, List]) -> Dict[str, List]`（列存进、列存出），内部用 `map_col_to_row` / `map_row_to_col` 转换，逐行逻辑写在 `preprocess(row)` 里。自定义处理器按同样的模式写，参见 [Preprocessor](Preprocessor.md)。
