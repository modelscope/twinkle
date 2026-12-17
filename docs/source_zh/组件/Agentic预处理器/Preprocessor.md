# Agentic 预处理器

Agentic 预处理器模块提供了基于流水线的多轮对话数据质量过滤框架，用于 RLHF / Agentic 微调之前的训练数据清洗和过滤。

## QualityPreprocessor

`QualityPreprocessor` 是一个轻量级流水线运行器，接受过滤器列表并按顺序执行。每个步骤接收行列表，返回 `(kept, dropped)`，流水线会记录每步统计信息。

```python
from twinkle_agentic.preprocessor import QualityPreprocessor, HardFilter, DeadLoopFilter

pipeline = [
    HardFilter(min_user_chars=10),
    DeadLoopFilter(),
]
preprocessor = QualityPreprocessor(pipeline, dropped_log_path='dropped.jsonl')

# rows 是列格式的字典（Dataset.map 格式）
cleaned = preprocessor(rows)
```

### 参数

| 参数 | 类型 | 说明 |
|------|------|------|
| `pipeline` | `List[Callable]` | 有序的过滤步骤列表。每个步骤接收 `List[Dict]`，返回 `(kept, dropped)`。 |
| `dropped_log_path` | `str` | 可选的 JSONL 文件路径，用于记录被丢弃的行及步骤名称和原因。多进程下每个 worker 写 `dropped.jsonl.<pid>` 分片，用 `merge_dropped_shards(path)` 合并；重跑前用 `truncate_dropped_logs(path)` 清理旧分片。 |
| `drop_mode` | `str` | `'inline'`（默认）批内直接删行，返回变短的列，HF `map` 须配 `remove_columns` 否则出现残留行；`'mark'` 返回等长列，被丢弃的行打 `_keep=False` 标记，由调用方随后 `filter` 真正删除。 |

`drop_mode='mark'` 的流水线推荐用 `run_quality_pipeline(dataset, pipeline, num_proc=...)` 运行：它先 `map`（行数不变）再按 `_keep` 列 `filter`，最后移除该临时列，避免 HF 多进程 map 的残留行问题。

## 内置过滤器

### HardFilter

基于硬规则的过滤器，使用确定性规则移除质量差的行。支持多语言检测（EN/ZH/JA/KO）。

```python
from twinkle_agentic.preprocessor import HardFilter

f = HardFilter(
    min_user_chars=10,           # 非 CJK 用户查询最小字符数
    min_user_chars_cjk=6,        # CJK 用户查询最小字符数
    min_assistant_chars_2turn=80, # 两轮对话中助手回复最小长度
    min_thinking_chars=200,      # 思考链最小长度（可豁免过滤）
    system_deny_keywords=['hack', 'exploit'],
    max_chars_per_round=50000,
    max_total_chars=200000,
    max_rounds=50,
)
```

**丢弃原因：** `trivial_single_turn`（平凡单轮）、`shallow_reply`（浅回复）、`all_empty_assistant`（全空助手）、`system_deny_keyword`（系统拒绝关键词）、`round_too_long`（单轮过长）、`total_too_long`（总长过长）、`too_many_rounds`（轮次过多）

### DeadLoopFilter

检测助手消息中的犹豫/死循环模式——重复自我纠正、级联纠正和高 n-gram 重复。

```python
from twinkle_agentic.preprocessor import DeadLoopFilter

f = DeadLoopFilter(
    hesitation_density_threshold=7.0,   # 每 1000 字符犹豫标记数（响应）
    cascade_threshold=5,                 # 窗口内级联标记数
    cascade_window=800,                  # 窗口大小（字符）
    repetition_threshold=0.45,           # N-gram 重复率
    think_hesitation_density_threshold=15.0,  # <think> 块更宽松
    think_repetition_threshold=0.65,
)
```

对 `<think>` 推理块使用更宽松的阈值（允许自由发散），对可见响应使用更严格的阈值。

### DedupFilter

全局最长优先去重。签名由第一个真实用户轮次（首尾）和第一个助手回复推导。

```python
from twinkle_agentic.preprocessor import DedupFilter

f = DedupFilter(prefix_chars=100, asst_chars=100)
kept, dropped = f(all_rows)  # 必须在一次调用中传入整个数据集
```

> **注意：** `DedupFilter` 需要在单次调用中接收完整数据集。**不要**将它放入 `QualityPreprocessor` 中（后者按批处理）。请在流水线之前或之后单独运行。

### RefuseFilter

检测助手回复中的自我引用式拒绝（如"我无法帮助您"）。多语言模式匹配（EN/ZH/JA/KO）。默认扫描全部 assistant 轮次（多轮对话可能只在后面的轮次拒绝）；`scan_all_assistants=False` 只查第一条。`scan_reasoning=True` 时连 `reasoning_content` / `thinking` 一起扫，默认关闭——推理段常先演练拒绝措辞再推翻，扫它会抬高误报。

```python
from twinkle_agentic.preprocessor import RefuseFilter

f = RefuseFilter(check_window=600)  # 每条 assistant 消息仅检查前 N 个字符，0 为整条
```

### TokenSoupFilter

检测乱码/token-soup 输出，检查替换字符、控制字符、私用区 Unicode、泄漏的特殊 token、单字符重复和脚本混乱。

```python
from twinkle_agentic.preprocessor import TokenSoupFilter

f = TokenSoupFilter(
    replacement_char_ratio=0.02,
    special_token_count=20,
    script_chaos_threshold=0.55,
)
```

### PIIPresidioFilter

基于 Microsoft Presidio + spaCy NER + Faker 的多语言 PII 检测和重写。检测并替换个人身份信息（姓名、邮箱、电话号码、地址等）。

```python
from twinkle_agentic.preprocessor import PIIPresidioFilter

f = PIIPresidioFilter(languages=['en', 'zh'])
```

### IntentClassifier

启发式意图分类器，为每行标注检测到的意图，不依赖 LLM。它是标注器：默认不丢行，未检出意图的轮次标 `other`；`drop_no_key_rounds=True` 时才兼作过滤。

```python
from twinkle_agentic.preprocessor import IntentClassifier

classifier = IntentClassifier()                          # 默认检测器：tool_call / code / math
classifier = IntentClassifier(detectors=[...],           # 可插拔检测器管线
                              intent_field='intent',     # 标注写入的列名
                              drop_no_key_rounds=False)
```

标注结果：`row['intent']` 是主意图，`row['user_data']` 追加 `('intents', {轮次: 意图})`。同一轮次先命中的检测器优先。

**意图类别：** `tool_call`（工具调用）、`code`（代码）、`math`（数学）、`complex_logic`（复杂逻辑）、`reasoning`（推理）、`user_dissatisfaction`（用户不满）、`other`（其他）。默认只启用前三个检测器；`complex_logic` / `reasoning` / `user_dissatisfaction` 的检测器类仍可导入，经 `detectors=[...]` 启用。

### LanguageFilter

按用户语言过滤，保留 `allowed` 中的语言。判定前先去掉 system 提示、工具定义等非用户文本，只对真实用户文本做识别；用户文本短于 `min_chars` 时不识别直接保留；识别不出来时按 `keep_undetected` 决定，默认保留。语言识别用 `langid`，未安装时退回按 CJK 字符比例判断：比例超过 `cjk_threshold` 视为 `zh`，否则 `en`。

```python
from twinkle_agentic.preprocessor import LanguageFilter

f = LanguageFilter(allowed=('zh', 'en'), min_chars=20, keep_undetected=True)
```

### ModelFilter

按模型 ID 白名单过滤行，不匹配的行以 `model_not_allowed` 落入 `dropped.jsonl`。`patterns` 是正则前缀列表（大小写不敏感，后接统一的 `[-\w.]*` 变体后缀，`-Instruct`、`-Thinking-2507` 这类后缀都能匹配），对 `row[field]` 做 `fullmatch`。

```python
from twinkle_agentic.preprocessor import ModelFilter

f = ModelFilter(patterns=['qwen/qwen3-235b', 'deepseek-ai/deepseek-r1'], field='model_id')
```

不传 `patterns` 时用内置白名单：只放行大参数量的文本模型（minimax-m、internvl-2xxB、qwen3-xxx-b、qwen3-coder、mimo-v、glm、deepseek、kimi、step 等家族）。尺寸门槛写进模式本身：小于 100B 的变体（27B / 35B / 8B 等）匹配不上，Qwen3-VL 一类多模态家族也不在名单内，混合数据里这些行会被大量丢弃，属于预期行为。

### MessageNormalizer

三遍消息规范化：心跳剥离、工具调用重写、连续同角色消息合并。只改写不丢行；多模态 list 形态的 content 原样通过。

```python
from twinkle_agentic.preprocessor import MessageNormalizer

normalizer = MessageNormalizer()                    # normalize_tool_calls=True
normalizer = MessageNormalizer(normalize_tool_calls=False)   # 纯代码数据关掉工具调用重写
```

纯代码数据（如 MBPP）建议关掉工具调用重写：无标记的兜底解析匹配 `[name(` 形态，会误伤列表推导（`[abs(b - a) for ...]`）与下标调用（`count[ord(i)]`），把真实代码从 content 里删掉。

### MessageSanityFilter

messages 格式数据的结构与内容健全性过滤。每项检查是独立函数，可经构造开关单独启用；检查前先做规范化变换（多条 system 合并到首条、截到最后一条 assistant 等）。

```python
from twinkle_agentic.preprocessor import MessageSanityFilter

f = MessageSanityFilter(
    check_role_order=True,          # 角色顺序
    check_tool_matching=True,       # tool_calls 与 tool 消息配对
    check_content_integrity=True,   # 内容完整性
    check_lang_match=True,          # 语言一致
    check_agent_min_visible=True,   # agent 行最少可见文本
    trim_to_assistant=True,         # 截到最后一条 assistant
    filter_sensitive=True,          # 敏感词过滤
    sensitive_words_file=None, extra_sensitive_words=None,
    min_turns=2, max_msg_chars=80000, min_agent_visible_chars=50,
)
```

### data-juicer 包装过滤器

`data_juicer.py` 把 data-juicer 的算子包装成同一套 `(kept, dropped)` 接口（须安装 `data_juicer`）：

| 类 | 作用 | 主要参数 |
|---|---|---|
| `FixUnicodeFilter` | 修复错误编码的 Unicode（只改写不丢行） | `normalization='NFC'`、`role='assistant'` |
| `RemoveRepeatSentencesFilter` | 去除重复句子（只改写不丢行） | `lowercase=False`、`ignore_special_character=True`、`role='assistant'` |
| `SpecialCharsFilter` | 特殊字符比例超限的行丢弃 | `max_ratio=0.25`、`role='assistant'` |
| `TokenNumFilter` | 按 tokenizer 计 token 数，超出区间丢弃 | `hf_tokenizer='Qwen/Qwen2.5-0.5B'`、`min_num=10`、`max_num=8192`、`role='assistant'` |

## 完整流水线示例

```python
from twinkle_agentic.preprocessor import (
    QualityPreprocessor,
    HardFilter,
    DeadLoopFilter,
    RefuseFilter,
    TokenSoupFilter,
    MessageNormalizer,
    DedupFilter,
)

# 第一步：全局去重（必须在完整数据集上运行）
dedup = DedupFilter()
rows, _ = dedup(all_rows)

# 第二步：按批流水线
pipeline = [
    HardFilter(min_user_chars=10, max_rounds=30),
    DeadLoopFilter(),
    RefuseFilter(),
    TokenSoupFilter(),
    MessageNormalizer(),
]
preprocessor = QualityPreprocessor(pipeline, dropped_log_path='dropped.jsonl')
cleaned = preprocessor(rows)
```
