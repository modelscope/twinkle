# Agentic Preprocessor

The Agentic preprocessor module provides a pipeline-based, multi-turn conversation data quality filtering framework for cleaning and filtering training data before RLHF / Agentic fine-tuning.

## QualityPreprocessor

`QualityPreprocessor` is a lightweight pipeline runner that takes a list of filters and runs them in order. Each step receives a list of rows and returns `(kept, dropped)`, and the pipeline records per-step statistics.

```python
from twinkle_agentic.preprocessor import QualityPreprocessor, HardFilter, DeadLoopFilter

pipeline = [
    HardFilter(min_user_chars=10),
    DeadLoopFilter(),
]
preprocessor = QualityPreprocessor(pipeline, dropped_log_path='dropped.jsonl')

# rows is a dict of columns (Dataset.map format)
cleaned = preprocessor(rows)
```

### Parameters

| Parameter | Type | Description |
|------|------|------|
| `pipeline` | `List[Callable]` | Ordered list of filter steps. Each step receives `List[Dict]` and returns `(kept, dropped)`. |
| `dropped_log_path` | `str` | Optional JSONL file path used to record dropped rows along with the step name and reason. Under multiprocessing each worker writes a `dropped.jsonl.<pid>` shard; merge them with `merge_dropped_shards(path)`, and call `truncate_dropped_logs(path)` to clean up old shards before a rerun. |
| `drop_mode` | `str` | `'inline'` (default) removes rows directly within the batch and returns a shortened column, so HF `map` must be paired with `remove_columns`, otherwise stale rows remain; `'mark'` returns an equal-length column with dropped rows tagged `_keep=False`, and the caller then runs `filter` to actually remove them. |

For a pipeline with `drop_mode='mark'`, run it with `run_quality_pipeline(dataset, pipeline, num_proc=...)`: it first runs `map` (row count unchanged), then `filter`s on the `_keep` column, and finally removes that temporary column, which avoids the stale-row problem of HF multiprocess map.

## Built-in filters

### HardFilter

Rule-based filter that removes low-quality rows using deterministic rules. Supports multilingual detection (EN/ZH/JA/KO).

```python
from twinkle_agentic.preprocessor import HardFilter

f = HardFilter(
    min_user_chars=10,           # minimum characters for non-CJK user queries
    min_user_chars_cjk=6,        # minimum characters for CJK user queries
    min_assistant_chars_2turn=80, # minimum assistant reply length in two-turn conversations
    min_thinking_chars=200,      # minimum chain-of-thought length (can be exempted from filtering)
    system_deny_keywords=['hack', 'exploit'],
    max_chars_per_round=50000,
    max_total_chars=200000,
    max_rounds=50,
)
```

**Drop reasons:** `trivial_single_turn` (trivial single turn), `shallow_reply` (shallow reply), `all_empty_assistant` (all-empty assistant), `system_deny_keyword` (system deny keyword), `round_too_long` (single round too long), `total_too_long` (total length too long), `too_many_rounds` (too many rounds)

### DeadLoopFilter

Detects hesitation / dead-loop patterns in assistant messages: repeated self-correction, cascading corrections, and high n-gram repetition.

```python
from twinkle_agentic.preprocessor import DeadLoopFilter

f = DeadLoopFilter(
    hesitation_density_threshold=7.0,   # hesitation markers per 1000 characters (response)
    cascade_threshold=5,                 # cascade markers within the window
    cascade_window=800,                  # window size (characters)
    repetition_threshold=0.45,           # N-gram repetition rate
    think_hesitation_density_threshold=15.0,  # looser for <think> blocks
    think_repetition_threshold=0.65,
)
```

It uses looser thresholds for `<think>` reasoning blocks (free divergence is allowed) and stricter thresholds for the visible response.

### DedupFilter

Global longest-first deduplication. The signature is derived from the first real user turn (head and tail) and the first assistant reply.

```python
from twinkle_agentic.preprocessor import DedupFilter

f = DedupFilter(prefix_chars=100, asst_chars=100)
kept, dropped = f(all_rows)  # the whole dataset must be passed in a single call
```

> **Note:** `DedupFilter` needs to receive the complete dataset in a single call. **Do not** put it inside `QualityPreprocessor` (which processes in batches). Run it separately before or after the pipeline.

### RefuseFilter

Detects self-referential refusals in assistant replies (such as "I cannot help you"). Multilingual pattern matching (EN/ZH/JA/KO). By default it scans all assistant turns (in a multi-turn conversation the refusal may only appear in a later turn); `scan_all_assistants=False` checks only the first one. With `scan_reasoning=True` it also scans `reasoning_content` / `thinking`; this is off by default, because reasoning segments often rehearse refusal wording and then overturn it, so scanning them raises false positives.

```python
from twinkle_agentic.preprocessor import RefuseFilter

f = RefuseFilter(check_window=600)  # only the first N characters of each assistant message are checked; 0 means the whole message
```

### TokenSoupFilter

Detects garbled / token-soup output by checking replacement characters, control characters, private-use Unicode, leaked special tokens, single-character repetition, and script chaos.

```python
from twinkle_agentic.preprocessor import TokenSoupFilter

f = TokenSoupFilter(
    replacement_char_ratio=0.02,
    special_token_count=20,
    script_chaos_threshold=0.55,
)
```

### PIIPresidioFilter

Multilingual PII detection and rewriting based on Microsoft Presidio + spaCy NER + Faker. Detects and replaces personally identifiable information (names, emails, phone numbers, addresses, etc.).

```python
from twinkle_agentic.preprocessor import PIIPresidioFilter

f = PIIPresidioFilter(languages=['en', 'zh'])
```

### IntentClassifier

Heuristic intent classifier that labels each row with the detected intent without relying on an LLM. It is an annotator: by default it drops nothing and labels turns with no detected intent as `other`; only with `drop_no_key_rounds=True` does it also act as a filter.

```python
from twinkle_agentic.preprocessor import IntentClassifier

classifier = IntentClassifier()                          # default detectors: tool_call / code / math
classifier = IntentClassifier(detectors=[...],           # pluggable detector pipeline
                              intent_field='intent',     # column name the labels are written to
                              drop_no_key_rounds=False)
```

Annotation results: `row['intent']` is the primary intent, and `row['user_data']` gets `('intents', {turn: intent})` appended. Within a turn, the detector that hits first wins.

**Intent categories:** `tool_call` (tool call), `code` (code), `math` (math), `complex_logic` (complex logic), `reasoning` (reasoning), `user_dissatisfaction` (user dissatisfaction), `other` (other). Only the first three detectors are enabled by default; the detector classes for `complex_logic` / `reasoning` / `user_dissatisfaction` can still be imported and enabled via `detectors=[...]`.

### LanguageFilter

Filters rows by user language and keeps the languages in `allowed`. Before deciding, it strips non-user text such as system prompts and tool definitions, and runs language identification on the real user text only; if the user text is shorter than `min_chars`, it skips identification and keeps the row; if the language cannot be identified, `keep_undetected` decides, and the default is to keep. Language identification uses `langid`; if it is not installed, the filter falls back to the CJK character ratio: above `cjk_threshold` is treated as `zh`, otherwise `en`.

```python
from twinkle_agentic.preprocessor import LanguageFilter

f = LanguageFilter(allowed=('zh', 'en'), min_chars=20, keep_undetected=True)
```

### ModelFilter

Filters rows by a model ID allowlist; rows that do not match land in `dropped.jsonl` with `model_not_allowed`. `patterns` is a list of regex prefixes (case-insensitive, followed by a uniform `[-\w.]*` variant suffix, so suffixes such as `-Instruct` and `-Thinking-2507` all match) and is applied to `row[field]` with `fullmatch`.

```python
from twinkle_agentic.preprocessor import ModelFilter

f = ModelFilter(patterns=['qwen/qwen3-235b', 'deepseek-ai/deepseek-r1'], field='model_id')
```

If `patterns` is not passed, a built-in allowlist is used: only large text models pass (the minimax-m, internvl-2xxB, qwen3-xxx-b, qwen3-coder, mimo-v, glm, deepseek, kimi, step families, etc.). The size threshold is baked into the pattern itself: variants smaller than 100B (27B / 35B / 8B, etc.) do not match, and multimodal families such as Qwen3-VL are not on the list either. In mixed data these rows are dropped in large numbers, which is expected.

### MessageNormalizer

Three-pass message normalization: heartbeat stripping, tool call rewriting, and merging of consecutive same-role messages. It only rewrites and never drops rows; multimodal list-form content passes through unchanged.

```python
from twinkle_agentic.preprocessor import MessageNormalizer

normalizer = MessageNormalizer()                    # normalize_tool_calls=True
normalizer = MessageNormalizer(normalize_tool_calls=False)   # turn off tool call rewriting for pure-code data
```

For pure-code data (such as MBPP), turning off tool call rewriting is recommended: the unmarked fallback parser matches the `[name(` shape and misfires on list comprehensions (`[abs(b - a) for ...]`) and subscript calls (`count[ord(i)]`), removing real code from content.

### MessageSanityFilter

Structural and content sanity filtering for messages-format data. Each check is an independent function and can be enabled individually through constructor switches; before checking, it applies normalization transforms (merging multiple system messages into the first one, trimming to the last assistant message, etc.).

```python
from twinkle_agentic.preprocessor import MessageSanityFilter

f = MessageSanityFilter(
    check_role_order=True,          # role order
    check_tool_matching=True,       # tool_calls paired with tool messages
    check_content_integrity=True,   # content integrity
    check_lang_match=True,          # language consistency
    check_agent_min_visible=True,   # minimum visible text in agent rows
    trim_to_assistant=True,         # trim to the last assistant message
    filter_sensitive=True,          # sensitive-word filtering
    sensitive_words_file=None, extra_sensitive_words=None,
    min_turns=2, max_msg_chars=80000, min_agent_visible_chars=50,
)
```

### data-juicer wrapper filters

`data_juicer.py` wraps data-juicer operators into the same `(kept, dropped)` interface (`data_juicer` must be installed):

| Class | Purpose | Main parameters |
|---|---|---|
| `FixUnicodeFilter` | Fixes mis-encoded Unicode (rewrite only, no drops) | `normalization='NFC'`, `role='assistant'` |
| `RemoveRepeatSentencesFilter` | Removes repeated sentences (rewrite only, no drops) | `lowercase=False`, `ignore_special_character=True`, `role='assistant'` |
| `SpecialCharsFilter` | Drops rows whose special-character ratio exceeds the limit | `max_ratio=0.25`, `role='assistant'` |
| `TokenNumFilter` | Counts tokens with a tokenizer and drops rows outside the range | `hf_tokenizer='Qwen/Qwen2.5-0.5B'`, `min_num=10`, `max_num=8192`, `role='assistant'` |

## Complete pipeline example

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

# Step 1: global deduplication (must run on the full dataset)
dedup = DedupFilter()
rows, _ = dedup(all_rows)

# Step 2: per-batch pipeline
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
