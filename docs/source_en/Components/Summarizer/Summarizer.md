
# Summarizer

`Summarizer` compresses a piece of text that exceeds a budget into shorter text. It is called in multi-turn rollouts when the context is close to its limit. Generation is done by the policy-side sampler; the `llm_backup` decorator routes part of the requests to an external teacher model based on confidence, and records whether the two outputs agree.

```python
from twinkle_agentic.summarizer import Summarizer

summarizer = Summarizer(sampler, compression_ratio=2.0, template=template)
short = summarizer(long_text, query='保留与用户最后一次提问相关的信息')
```

## Constructor arguments

| Parameter | Meaning |
|---|---|
| `backend` | A sampler, or an `API` client; the latter is wrapped into an `APISampler` together with `template` |
| `compression_ratio` | Target compression ratio; must be > 1 |
| `model_path` | Model identifier, for record-keeping only |
| `sampling_params` | Default sampling parameters; if not passed, generated from the budget as `temperature=0`, `max_tokens=max(512, budget*3+128)` |
| `system_prompt` | System message; default `'You are a text compression assistant.'` |
| `user_prompt_template` | User message template; must contain `{budget}` and `{text}`, may contain `{query}` |
| `min_budget_chars` | Lower bound of the budget (in characters). Default 250 |
| `template` | `Template`; special-token stripping reads its tokenizer, so the API path must pass it |
| `lora_path` | LoRA path used by the local sampler; when not passed, sampling explicitly uses the base model (`use_base_model=True`) to avoid sampling with the policy LoRA that is being synced into the sampler during training |
| `**rollout_kwargs` | Other arguments passed to the internal `MultiTurnRollout`; `max_turns` is fixed at 1 |

## Calling

`__call__(text, system=None, query=None, sampling_params=None) -> str`:

1. Budget `budget = max(min_budget_chars, ceil(len(text) / compression_ratio))`, in characters. When `budget >= len(text)`, the original text is returned without sampling.
2. Fill the system / user messages with the template and let the backend generate through a single-turn `MultiTurnRollout`; each trajectory can override the sampling parameters through `user_data.sampling_params`.
3. Post-processing: strip the outermost code fence and the tokenizer's special tokens (`all_special_tokens`, or `eos` / `pad` / `bos` if there are none). If the result is empty, contains no alphanumeric characters, or is not shorter than the original, return the original; otherwise return the compressed text.

`sampling_params` precedence: passed at call time > passed at construction > generated from the budget.

## llm_backup routing

`_sample` is decorated with `@llm_backup(key_params=['query'])` and keeps a confidence per `query` bucket (the share of historical comparisons in which the student and teacher outputs were the same):

- With the confidence as probability, go to the student (the policy-side sampler); of these, `sample_rate=0.2` of the requests also call the teacher for comparison, and the teacher output is used instead when they disagree.
- Otherwise go to the teacher, and also call the student for comparison; the teacher output is returned.
- The confidence is recomputed once every `LLM_BACKUP_REFRESH_INTERVAL` (default 50) calls.

The teacher is built from environment variables: `LLM_BACKUP_MODEL` (default `qwen3.7-max`), `LLM_BACKUP_API_KEY`, `LLM_BACKUP_BASE_URL`, `LLM_BACKUP_TIMEOUT` (120 seconds), `LLM_BACKUP_MAX_RETRIES` (2). When `LLM_BACKUP_DUMP_PATH` is set, each comparison appends `{key, trajectory, student, teacher, match}` to that JSONL file, which can be turned directly into SFT data.

The confidence starts at 0, so the first few calls all go to the teacher; if no teacher endpoint is configured, these requests fail. When no teacher is needed, override `_sample` in a subclass to remove the decorator.

## Subclasses

Compressors for different scenarios inherit `Summarizer` and pass their own `system_prompt`, `user_prompt_template`, and `lora_path`; `_sample` and the post-processing are reused.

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
