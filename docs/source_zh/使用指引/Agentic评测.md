# Agentic 评测

用 `Evaluator` 可以评测已经部署的模型，也可以在训练或采样流程中评测当前模型。你可以选用 EvalScope 的现成基准，或用本地数据评测自己的任务。

```bash
pip install 'twinkle-kit[eval]'
```

| 你要评测的模型 | 入口 | 支持的输入 |
| --- | --- | --- |
| OpenAI 兼容服务上的模型 | `api=OpenAI(...)` | 文本、单张或多张图片、整段视频、WAV 或 MP3 音频 |
| Twinkle 采样器中的模型 | `sampler=...` | 文本，以及采样器支持的图片输入 |

可用模态取决于模型和服务。用 Twinkle 采样器评测图片时，请配置支持视觉的模型和对应模板。下面的视觉评测示例以文本作答。构造参数、两条路径的行为与错误类型见 [Evaluator](../组件/评测器/Evaluator.md)。

## 用模型 API 跑一次评测

将你的 DashScope API Key 设置为环境变量 `DASHSCOPE_API_KEY`。下面用 `qwen3.8-flash` 评测 OCRBench 的两道常规文字识别题。首次运行会下载评测数据。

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

`run()` 返回按数据集名称索引的报告。这里的 `score` 是两道题的得分，`output_dir` 指向保存结果的目录。要再跑一轮，请新建一个 `Evaluator`。

评测文本问答可把 `datasets` 改为 `['gsm8k']`，并删掉 OCRBench 的 `dataset_args`。评测函数调用可选择 `bfcl_v4` 和支持工具调用的模型。

## 评测已有的 Twinkle 采样器

如果已经配置好 `sampler`，可以先用两道 GSM8K 数学题试跑。[vLLM 采样器配置](../组件/采样器/vLLMSampler.md)

```python
evaluator = Evaluator(sampler=sampler, datasets=['gsm8k'], task_config={'limit': 2})
reports = evaluator.run()
print('GSM8K 得分', reports['gsm8k'].score)
```

使用 Client/Server 的 `HTTPSampler` 时，还要向 `Evaluator` 传入 `model_id`，例如 `model_id='Qwen/Qwen3.5-4B'`。

评测已保存的 LoRA 时，可用 `sampler_kwargs={'adapter_path': ...}` 指定快照。vLLM 直连填写本地路径，`HTTPSampler` 填写保存采样权重时返回的 URI，例如 `twinkle://my-run/sampler_weights/my-adapter`。服务端已部署的 LoRA 可以用 `HTTPSampler` 的 `adapter_name` 选择。

## 用自己的图片做问答评测

将下面一行保存为 `vision-eval.jsonl`，换成你的图片绝对路径，并按图片内容填写问题和参考答案。每行是一道题。

```json
{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"/path/to/image.jpg"}},{"type":"text","text":"读出图片里的文字。"}]}],"answer":"示例文字"}
```

将模型 API 示例的 `datasets` 和 `task_config` 换成下面的配置，再创建 `Evaluator` 并运行。有支持图片的采样器时，也可以使用这份数据。

```python
datasets = ['general_vqa']
task_config = {
    'dataset_hub': 'Local',
    'dataset_args': {'general_vqa': {'local_path': 'vision-eval.jsonl'}},
}
```

评测视频或音频时，使用支持相应输入的 OpenAI 兼容服务。视频样本用 `video_url.url` 指向完整视频，省略 `start`、`end` 和 `fps`。这些字段放在 `video_url` 内会报错，放在 `video_url` 同级会被忽略。
