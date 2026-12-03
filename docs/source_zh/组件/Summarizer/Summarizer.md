
# Summarizer

`Summarizer` 把一段超出预算的文本压缩成更短的文本，供多轮 rollout 中上下文接近上限时调用。生成由策略侧 sampler 完成；`llm_backup` 装饰器按置信度把一部分请求转给外部教师模型，并记录两者的输出是否一致。

```python
from twinkle_agentic.summarizer import Summarizer

summarizer = Summarizer(sampler, compression_ratio=2.0, template=template)
short = summarizer(long_text, query='保留与用户最后一次提问相关的信息')
```

## 构造参数

| 参数 | 含义 |
|---|---|
| `backend` | sampler，或 `API` 客户端；后者与 `template` 一起包装成 `APISampler` |
| `compression_ratio` | 目标压缩倍率，须 > 1 |
| `model_path` | 模型标识，仅作记录 |
| `sampling_params` | 默认采样参数；不传则按预算生成 `temperature=0`、`max_tokens=max(512, budget*3+128)` |
| `system_prompt` | system 消息，默认 `'You are a text compression assistant.'` |
| `user_prompt_template` | user 消息模板，必须含 `{budget}` 与 `{text}`，可含 `{query}` |
| `min_budget_chars` | 预算下限（字符数），默认 250 |
| `template` | `Template`；特殊 token 剥离读它的 tokenizer，API 路径必须传 |
| `lora_path` | 本地 sampler 使用的 LoRA 路径；不传时显式用基模采样（`use_base_model=True`），避免采样到训练中同步进 sampler 的策略 LoRA |
| `**rollout_kwargs` | 传给内部 `MultiTurnRollout` 的其他参数；`max_turns` 固定为 1 |

## 调用

`__call__(text, system=None, query=None, sampling_params=None) -> str`：

1. 预算 `budget = max(min_budget_chars, ceil(len(text) / compression_ratio))`，单位是字符数。`budget >= len(text)` 时原文返回，不采样。
2. 用模板填充 system / user 两条消息，经单轮 `MultiTurnRollout` 让 backend 生成；每条轨迹可通过 `user_data.sampling_params` 覆盖本次采样参数。
3. 后处理：去掉最外层的代码围栏与 tokenizer 的特殊 token（`all_special_tokens`，没有则 `eos` / `pad` / `bos`）。结果为空、不含字母数字或长度不小于原文时返回原文，否则返回压缩文本。

`sampling_params` 优先级：调用时传入 > 构造时传入 > 按预算生成。

## llm_backup 路由

`_sample` 被 `@llm_backup(key_params=['query'])` 装饰，按 `query` 分桶维护一个置信度（历史比较中学生与教师输出相同的比例）：

- 以置信度为概率走学生（策略侧 sampler）；其中 `sample_rate=0.2` 的请求同时调用教师做比较，不一致时改用教师输出。
- 否则走教师，并同时调用学生做比较，返回教师输出。
- 每 `LLM_BACKUP_REFRESH_INTERVAL`（默认 50）次调用重算一次置信度。

教师由环境变量构造：`LLM_BACKUP_MODEL`（默认 `qwen3.7-max`）、`LLM_BACKUP_API_KEY`、`LLM_BACKUP_BASE_URL`、`LLM_BACKUP_TIMEOUT`（120 秒）、`LLM_BACKUP_MAX_RETRIES`（2）。设置 `LLM_BACKUP_DUMP_PATH` 后，每次比较把 `{key, trajectory, student, teacher, match}` 追加写到该 JSONL 文件，可直接整理成 SFT 数据。

置信度初始为 0，前若干次调用全部走教师；未配置教师端点时这些请求会失败。不需要教师时在子类中覆盖 `_sample` 去掉装饰器。

## 子类

不同场景的压缩器继承 `Summarizer`，传自己的 `system_prompt`、`user_prompt_template` 与 `lora_path`；`_sample` 与后处理沿用。

```python
class ToolHistorySummarizer(Summarizer):
    def __init__(self, backend, **kwargs):
        super().__init__(
            backend,
            system_prompt='You compress tool call histories for an agent.',
            user_prompt_template='## Query\n{query}\n\n## Target length\n{budget} chars\n\n## History\n{text}',
            lora_path='ms://org/tool-summarizer',
            **kwargs)
```
