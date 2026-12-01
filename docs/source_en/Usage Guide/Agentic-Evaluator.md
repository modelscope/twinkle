# Agentic Evaluator

Install evaluation support separately:

```bash
pip install 'twinkle-kit[eval]'
```

`twinkle_agentic.evaluator.Evaluator` is a single-use facade for EvalScope's native runner. EvalScope owns datasets, agent loops, tools, judges, caches, metrics, and reports; Twinkle only adapts the candidate model boundary.
The `eval` extra uses EvalScope 1.15.1 or a later 1.15 patch release.

## Protocol API

```python
from twinkle_agentic.evaluator import Evaluator
from twinkle_agentic.protocol.openai import OpenAI

reports = Evaluator(
    api=OpenAI(model='qwen3.8-flash', api_key='...', base_url='https://example.com/v1'),
    datasets=['gsm8k', 'bfcl_v4'],
    task_config={'generation_config': {'temperature': 0.0}},
).run()
```

## Sampler

```python
from twinkle_agentic.evaluator import Evaluator

reports = Evaluator(
    sampler=sampler,
    datasets=['gsm8k'],
    template=template,
    sampler_kwargs={'adapter_uri': 'twinkle://my-adapter'},
    task_config={'limit': 100, 'generation_config': {'max_tokens': 2048}},
).run()
```

The sampler path micro-batches compatible EvalScope requests when the engine does not batch them itself. `template.parse_tool_call()` is required for tool benchmarks unless the sampler returns structured assistant tool calls. The HTTP sampler accepts either Twinkle `SamplingParams` or a mapping.

## Multimodal evaluation

| Entry point | User message inputs |
| --- | --- |
| `api=OpenAI(...)` | Images, whole videos, and WAV or MP3 audio, subject to endpoint and model support |
| `sampler=...` | Images and whole videos with a compatible model and template. vLLM supports direct and Twinkle Client/Server HTTP access. |

The model responds with text. Video clips with sample-level `start`, `end`, or `fps` fields raise an error. For whole videos, the endpoint or sampler template controls frame sampling. A Qwen sampler needs a video reader supported by `qwen-vl-utils`, such as Decord on Linux. The sampler entry point rejects audio.

The following example evaluates one local image. Set `EVAL_IMAGE` to a picture containing text and `DASHSCOPE_API_KEY` to your DashScope credential. Replace the question and answer to suit the image.

```python
import json
import os
from pathlib import Path

from twinkle_agentic.evaluator import Evaluator
from twinkle_agentic.protocol.openai import OpenAI

image = Path(os.environ['EVAL_IMAGE']).resolve(strict=True)
dataset = Path('vision-eval.jsonl').resolve()
row = {
    'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': str(image)}},
        {'type': 'text', 'text': 'Read the text in the image.'},
    ]}],
    'answer': 'example',
}
dataset.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
task_config = {
    'dataset_hub': 'Local',
    'dataset_args': {'general_vqa': {'local_path': str(dataset)}},
    'generation_config': {'temperature': 0.0, 'max_tokens': 128},
}
reports = Evaluator(
    api=OpenAI(model='qwen3.8-flash', api_key=os.environ['DASHSCOPE_API_KEY'],
               base_url='https://dashscope.aliyuncs.com/compatible-mode/v1'),
    datasets=['general_vqa'],
    task_config=task_config,
).run()
```

For vLLM, pass `sampler=` with the same `datasets` and `task_config`. Configure the sampler with a vision-capable model and its template, such as `Qwen/Qwen3.5-4B` with `Qwen3_5Template`. When using the Client/Server `HTTPSampler` wrapper, also pass `model_id='Qwen/Qwen3.5-4B'` to `Evaluator`. To select a saved LoRA, pass `sampler_kwargs={'adapter_path': ...}` with a local snapshot path for direct vLLM or a Twinkle snapshot URI for HTTP. For a deployed adapter alias, construct `HTTPSampler(..., adapter_name=...)` with that alias.

## Capability boundary

The evaluator also supports text chat, function calling, and EvalScope native AgentLoop tasks. It accepts non-streaming generation with the Native backend and rejects nested Twinkle rollout loops. For OpenAI-compatible endpoints, `top_k` is an endpoint extension. `logprobs=True` requests token log probabilities, with `top_logprobs` controlling the number of alternatives per token.

`run()` returns EvalScope's `dict[str, Report]` unchanged. `resolved_task_config` exposes the constructed EvalScope configuration, and `output_dir` becomes available after EvalScope resolves the run directory. See EvalScope `TaskConfig` for pass-through fields and install its benchmark-specific extras separately when needed.
