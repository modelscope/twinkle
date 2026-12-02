# Agentic Evaluation

Use `Evaluator` to evaluate a deployed model or the model in your Twinkle training and sampling workflow. You can choose an EvalScope benchmark or evaluate a task using your own data.

```bash
pip install 'twinkle-kit[eval]'
```

| Model to evaluate | Entry point | Supported inputs |
| --- | --- | --- |
| A model on an OpenAI-compatible service | `api=OpenAI(...)` | Text, one or more images, whole videos, WAV or MP3 audio |
| A model in a Twinkle sampler | `sampler=...` | Text and images supported by the sampler |

Available inputs depend on the model and service. For image evaluation with a Twinkle sampler, configure a vision-capable model and its template. The vision tasks below expect text answers.

## Run a benchmark through a model API

Set `DASHSCOPE_API_KEY` to your DashScope API key. This example uses `qwen3.8-flash` to answer two regular text recognition questions from OCRBench. The first run downloads the benchmark data.

```python
import os

from twinkle_agentic.evaluator import Evaluator
from twinkle_agentic.protocol.openai import OpenAI

api = OpenAI(
    model='qwen3.8-flash',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
)
datasets = ['ocr_bench']
task_config = {
    'dataset_args': {'ocr_bench': {'subset_list': ['Regular Text Recognition']}},
    'limit': 2,
}
evaluator = Evaluator(api=api, datasets=datasets, task_config=task_config)
reports = evaluator.run()
print('OCRBench score', reports['ocr_bench'].score)
print('Results directory', evaluator.output_dir)
```

`run()` returns reports keyed by dataset name. Here, `score` is the result for the two questions, and `output_dir` points to the saved results. Create a new `Evaluator` for another run.

For text question answering, use `datasets=['gsm8k']` and remove the OCRBench `dataset_args`. For function calling, choose `bfcl_v4` and a model that supports tool calls.

## Evaluate an existing Twinkle sampler

If you already have a configured `sampler`, try it on two math questions from GSM8K. [vLLM sampler setup](../Components/Sampler/vLLMSampler.md)

```python
evaluator = Evaluator(sampler=sampler, datasets=['gsm8k'], task_config={'limit': 2})
reports = evaluator.run()
print('GSM8K score', reports['gsm8k'].score)
```

When using the Client/Server `HTTPSampler`, also provide `model_id` to `Evaluator`, for example `model_id='Qwen/Qwen3.5-4B'`.

To evaluate a saved LoRA, specify its snapshot with `sampler_kwargs={'adapter_path': ...}`. Use a local path for direct vLLM or the URI returned by a Twinkle sampler save, such as `twinkle://my-run/sampler_weights/my-adapter`, for `HTTPSampler`. To use a LoRA already deployed on the server, set `adapter_name` on `HTTPSampler`.

## Evaluate questions about your own images

Save the following line as `vision-eval.jsonl`. Replace the absolute image path, question, and reference answer with your own. Put one question on each line.

```json
{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"/path/to/image.jpg"}},{"type":"text","text":"Read the text in the image."}]}],"answer":"example"}
```

Replace `datasets` and `task_config` in the model API example with these values, then create and run an `Evaluator`. You can also use this data with a sampler that supports images.

```python
datasets = ['general_vqa']
task_config = {
    'dataset_hub': 'Local',
    'dataset_args': {'general_vqa': {'local_path': 'vision-eval.jsonl'}},
}
```

For video or audio evaluation, choose an OpenAI-compatible service that supports the input. For video, use `video_url.url` to point to the complete video. Omit `start`, `end`, and `fps`. The evaluator rejects these fields inside `video_url`. When placed alongside `video_url`, these three fields are ignored.
