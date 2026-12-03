# Agentic Evaluation

Use `Evaluator` to evaluate a deployed model, or to evaluate the current model during training or sampling. You can use ready-made EvalScope benchmarks, or evaluate your own task with local data.

```bash
pip install 'twinkle-kit[eval]'
```

| Model to evaluate | Entry point | Supported inputs |
| --- | --- | --- |
| Model on an OpenAI-compatible service | `api=OpenAI(...)` | Text, one or more images, a full video, WAV or MP3 audio |
| Model in a Twinkle sampler | `sampler=...` | Text, plus image input if the sampler supports it |

The available modalities depend on the model and the service. When you evaluate images with a Twinkle sampler, configure a vision-capable model and the matching template. The vision evaluation example below answers in text. For the constructor arguments, the behavior of the two paths, and the error types, see [Evaluator](../Components/Evaluator/Evaluator.md).

## Run an evaluation against a model API

Set your DashScope API Key as the environment variable `DASHSCOPE_API_KEY`. The example below uses `qwen3.8-flash` to evaluate two regular text recognition questions from OCRBench. The first run downloads the evaluation data.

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
print('OCRBench 得分', reports['ocr_bench'].score)
print('保存目录', evaluator.output_dir)
```

`run()` returns reports indexed by dataset name. Here `score` is the score on the two questions, and `output_dir` points to the directory that holds the results. To run another round, create a new `Evaluator`.

To evaluate text QA, change `datasets` to `['gsm8k']` and remove the OCRBench `dataset_args`. To evaluate function calling, choose `bfcl_v4` and a model that supports tool calling.

## Evaluate an existing Twinkle sampler

If you have already configured a `sampler`, try a quick run with two GSM8K math questions first. [vLLM sampler configuration](../Components/Sampler/vLLMSampler.md)

```python
evaluator = Evaluator(sampler=sampler, datasets=['gsm8k'], task_config={'limit': 2})
reports = evaluator.run()
print('GSM8K 得分', reports['gsm8k'].score)
```

When you use the Client/Server `HTTPSampler`, also pass `model_id` to `Evaluator`, for example `model_id='Qwen/Qwen3.5-4B'`.

To evaluate a saved LoRA, specify its snapshot with `sampler_kwargs={'adapter_path': ...}`. Use a local path for direct vLLM or the URI returned by a Twinkle sampler save, such as `twinkle://my-run/sampler_weights/my-adapter`, for `HTTPSampler`. To use a LoRA already deployed on the server, set `adapter_name` on `HTTPSampler`.

## Evaluate with your own images in a QA task

Save the following line as `vision-eval.jsonl`, replace the image with your absolute path, and fill in the question and reference answer according to the image content. Each line is one question.

```json
{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"/path/to/image.jpg"}},{"type":"text","text":"读出图片里的文字。"}]}],"answer":"示例文字"}
```

Replace `datasets` and `task_config` in the model API example with the configuration below, then create an `Evaluator` and run it. You can also use this data when you have a sampler that supports images.

```python
datasets = ['general_vqa']
task_config = {
    'dataset_hub': 'Local',
    'dataset_args': {'general_vqa': {'local_path': 'vision-eval.jsonl'}},
}
```

To evaluate video or audio, use an OpenAI-compatible service that supports the corresponding input. For video samples, point `video_url.url` to the full video and omit `start`, `end`, and `fps`. Placing these fields inside `video_url` raises an error; placing them at the same level as `video_url` is ignored.
