# Agentic 评测

评测能力是可选依赖：

```bash
pip install 'twinkle-kit[eval]'
```

`twinkle_agentic.evaluator.Evaluator` 是 EvalScope Native runner 的一次性轻量封装。数据集、AgentLoop、工具、Judge、缓存、指标和报告仍由 EvalScope 负责，Twinkle 只适配被评测模型。
`eval` 可选依赖使用 EvalScope 1.15.1 或更高的 1.15 补丁版本。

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

Sampler 引擎没有自行组批时，Evaluator 会将兼容的请求组成微批。工具评测要求 sampler 返回结构化 tool calls，或提供 `template.parse_tool_call()`。HTTP sampler 同时接受 Twinkle `SamplingParams` 和字典。

## 多模态评测

| 入口 | 用户消息支持的输入 |
| --- | --- |
| `api=OpenAI(...)` | 图片、整段视频、WAV 或 MP3 音频，具体取决于模型与服务端 |
| `sampler=...` | 使用支持视觉的模型和模板时，可以输入图片和整段视频。vLLM 支持直连和 Twinkle Client/Server HTTP 调用。 |

模型以文本作答。视频样本如果指定了 `start`、`end` 或 `fps`，评测会报错。整段视频由模型服务或 sampler 模板控制抽帧。Qwen sampler 需要安装 `qwen-vl-utils` 支持的视频解码器，例如 Linux 上的 Decord。Sampler 入口会拒绝音频。

下面用一张本地图片跑 `general_vqa`。将环境变量 `EVAL_IMAGE` 指向一张带文字的图片，设置 `DASHSCOPE_API_KEY`，再按图片内容填写问题和参考答案。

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
        {'type': 'text', 'text': '读出图片里的文字。'},
    ]}],
    'answer': '示例文字',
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

用 vLLM 评测时，复用同一组 `datasets` 和 `task_config`，向 `Evaluator` 传入配置好的 `sampler=`。模型与模板应支持视觉输入，例如 `Qwen/Qwen3.5-4B` 搭配 `Qwen3_5Template`。如果使用 Client/Server 的 `HTTPSampler`，还需向 `Evaluator` 传入 `model_id='Qwen/Qwen3.5-4B'`。评测已保存的 LoRA 时，通过 `sampler_kwargs={'adapter_path': ...}` 选择快照，vLLM 直连传本地路径，HTTP 传 Twinkle 快照 URI。也可以在 `HTTPSampler(..., adapter_name=...)` 中指定服务端已部署的 LoRA 别名。

## 能力边界

Evaluator 也支持文本对话、函数调用和 EvalScope Native AgentLoop。评测使用 Native backend 和非流式生成，禁止嵌套 Twinkle rollout。OpenAI 兼容入口的 `top_k` 取决于服务端是否支持该扩展。`logprobs=True` 会请求生成 token 的对数概率，`top_logprobs` 控制每个位置的候选数量。

`run()` 原样返回 EvalScope 的 `dict[str, Report]`。`resolved_task_config` 可获取实际构建的配置，EvalScope 创建输出目录后可通过 `output_dir` 获取。其余透传字段请参考 EvalScope `TaskConfig`；benchmark 的额外依赖仍应按 EvalScope 文档单独安装。
