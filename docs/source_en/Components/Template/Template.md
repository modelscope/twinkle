# Template

`Template` renders a `Trajectory` into model input: it uses the processor's chat template to render `messages` and `tools` to text and tokenize them, collects multimodal media, and produces training fields such as `labels`, `position_ids` and `attention_mask`. Text-only models use the base class; models with multimodal input or special encoding protocols have subclasses, see [Template mapping](DeepSeekV4Template.md).

```python
from twinkle.template import Template

template = Template(model_id='Qwen/Qwen3.5-4B', max_length=2048, truncation_strategy='left')
row = template.encode(trajectory)                      # training: with labels
prompt = template.encode_prompt(trajectory, backend='vllm')   # inference: starts and ends with assistant
```

## Constructor arguments

| Argument | Meaning |
|---|---|
| `model_id` | Model ID / local path that contains a tokenizer or processor; when `None`, `processor.name_or_path` is used; if neither exists, an error is raised. Only processor-related files are downloaded, not the weights |
| `use_chat_template` | Whether to use `apply_chat_template`. `False` is for pretraining, where text is concatenated directly |
| `max_length` | Maximum length of a single sample. When `None`, the processor's `max_model_len` is used, falling back to `max_position_embeddings` in the model config |
| `truncation_strategy` | Handling of over-long samples: `raise` raises an error; `left` / `right` truncates from the left / right; `split` cuts into multiple `max_length` segments (not supported for multimodal, `LazyDataset`, `IterablePackingDataset` or preference samples); `delete` makes a single `encode` raise `MaxLengthError`, and `batch_encode` drops the sample |
| `default_system` | Default system message added when the data has no system message |
| `enable_thinking` | Thinking-mode switch; `None` uses the class attribute `default_enable_thinking` (`False` in the base class). It determines how `reasoning_content` is rendered and decoded |
| `media_types` | Subset of the supported media types `{'image', 'video', 'audio'}`; when not given, inferred from the processor |
| `processor` | An already-constructed processor / tokenizer; when given, nothing is loaded |
| `preserve_thinking` | Whether to keep the thinking segments of previous assistant turns in multi-turn conversations |
| `padding_side` | `left` / `right`, used by `finalize_batch` during batching |
| `**kwargs` | Passed to `from_pretrained` of `AutoProcessor` / `AutoTokenizer`; `trust_remote_code` defaults to `TWINKLE_TRUST_REMOTE_CODE` |

The encoding pipeline has three stages: preprocessing (`_add_default_system` → `_to_standard_reasoning_content` → `_build_standard_messages`), encoding (`_encode_messages`, chat template or pretraining concatenation), and post-processing (`_check_max_length` → `_add_attention_fields` → `_roll_labels`). Subclasses override each stage as needed; `pre_pipeline_names` / `post_pipeline_names` can be replaced at the class level.

## Encoding intents

The behavior of `encode` is decided by `EncodeIntent(add_generation_prompt, with_labels, expand_media)`; four are predefined:

| Intent | Meaning |
|---|---|
| `TRAIN` | No generation prefix, with `labels`, expands media tokens. Default when `encode()` is called without `intent` / `add_generation_prompt` |
| `INFER` | Appends the assistant generation prefix, without `labels`. Used when `add_generation_prompt=True` |
| `ENGINE` | Same as `INFER` but does not expand media tokens; the inference engine handles media itself |
| `SCORE` | No prefix and no `labels`, allows a prompt that ends with a user message. `encode_prompt(..., add_generation_prompt=False)` uses it to score a prompt |

`with_labels=True` and `add_generation_prompt=True` are mutually exclusive: an open generation prefix has no answer to supervise. `labels` are shifted left exactly once, with the last position filled by `-100`; when `loss_scale` / `completion_mask` are present, they are shifted the same way. Multimodal trajectories keep both training `input_ids` (media tokens expanded) and serving `engine_input_ids`; text-only trajectories reuse `input_ids` when `engine_input_ids` is absent.

## Methods

```python
encode(sample=None, add_generation_prompt=None, *, intent=None, engine='vllm', return_length=False, **kwargs)
batch_encode(trajectories, add_generation_prompt=None, *, intent=None, engine='vllm', return_length=False, **kwargs)
```

- `encode` returns one `InputFeature` (its fields are merged into `Trajectory`); with `truncation_strategy='split'` it returns a list. Preference samples (`PreferenceSample` / `KTOSample` or `{'chosen': ..., 'rejected': ...}`) have both sides encoded separately and return a dict of the same shape; each side must yield exactly one result.
- `engine`: `vllm` / `sglang` / `lmdeploy` / `transformers`, decides how special tokens are rendered.
- `batch_encode` accepts a list of rows or a column-oriented dict (the form produced by `datasets.map(batched=True)`) and returns a flat list or a column-oriented dict of the same length; with `truncation_strategy='delete'` it drops samples that raise `MaxLengthError`, and under the other strategies the exception is re-raised.
- `return_length=True` additionally writes a `length` field, which `PackingDataset` needs for packing.

```python
encode_prompt(sample, *, backend='vllm', add_generation_prompt=True) -> Trajectory
append_completion(prompt, tokens, *, appended_as='completion', tool_calls=None, message=None) -> Trajectory
```

- `encode_prompt`: the prompt for sampling; only one unsplit result is allowed; `add_generation_prompt=False` uses `SCORE` and writes `reasoning_started` (whether the prompt starts with thinking).
- `append_completion`: appends the actually generated `tokens` after `prompt` and returns a new trajectory with a structured assistant message, without re-encoding the sampled history. `message` is the already-decoded form of these tokens; pass it when an external API provides its own text answer, which skips decoding. Multi-turn rollout calls it once per turn.

```python
check(trajectory) -> Optional[Trajectory]          # returns the trajectory if it can be encoded, otherwise None and logs a warning
batch_check(trajectories) -> List[Optional[Trajectory]]
format_trajectory(trajectory, add_default_system=False)   # runs preprocessing only, no encoding
```

```python
decode_message(token_ids, *, context=None, structured_calls=None, **kwargs) -> DecodedResponse
decode_response(token_ids, *, context=None, **kwargs) -> DecodedResponse   # equals decode_message with first_token=True
decode(token_ids, *, context=None, **kwargs)                                # without context: tokenizer.decode returns text
batch_decode(token_ids, **kwargs) -> List[str]
parse_tool_call(decoded) -> list[dict]            # parses tool_calls from text with the registered tool-call parser
```

`DecodedResponse` is the shared structured decode result: content, `reasoning_content`, `tool_calls`, `finish_reason` and so on. `context` (`DecodeContext`) carries whether to parse tool calls, `reasoning_started`, the available `tools` and whether to skip special tokens; reuse the same context when decoding the same history across multiple turns.

```python
prepare_row(row)                # fills in attention / position fields for encoded rows that lack position_ids
collate_media(rows)             # merges the media of a batch of rows into a MediaBundle
finalize_batch(inputs)         # final cleanup before batching; the base class returns the input unchanged, subclasses override it per padding_side
bind_model(model)               # binds the model for use by _post_encode / pre_forward_hook
replace(**overrides)            # accepts only max_length and truncation_strategy, copies out a new template
```

## Registration and remote use

The in-process component's `set_template` accepts a template instance, a subclass, or a registered name; `Dataset.set_template('Qwen3_5Template', **kwargs)` constructs by name. A remote client passes only the registered name and the constructor config; classes and instances are not sent over HTTP; templates on the swift side are registered under the name `SwiftTemplate` through the worker startup hook, and an unregistered name raises an error directly without falling back to the base class.

> A template cannot be replaced by a function. When you need new encoding logic, inherit from `Template`: text-only models usually need only the base class, which encodes with `tokenizer.apply_chat_template`.
