
# DeepSeek-V4 模板

`DeepseekV4Template` 为 DeepSeek V4 提供原生编码：用其自带的 chat template 编码协议（随 twinkle 打包的 `deepseek_v4_encoding`）覆盖 `apply_chat_template`，支持思考模式与 DSML 工具调用块。

```python
from twinkle.template import DeepseekV4Template

template = DeepseekV4Template(
    model_id='deepseek-ai/DeepSeek-V4',
    enable_thinking=True,         # 开启思考模式；不传默认关闭
    max_length=8192,
)
```

构造参数与 `Template` 基类相同。`tool_call_stop` 返回 DSML 工具调用块的闭合标记：一个回复到一个块为止，而不是到一次调用为止。模型目录含自定义 `encoding/encoding_dsv4.py` 时优先加载它，否则用打包版本。

## 模板对应关系

| 模板 | 用于 | 与基类的差异 |
|---|---|---|
| `Template` | 纯文本模型 | `tokenizer.apply_chat_template`，推理段用 `<think>` 类标记区分 |
| `DeepseekV4Template` | DeepSeek V4 | 自定义 DSML 编码、原生思考模式开关、多 token EOS |
| `Qwen3_5Template` | Qwen3.5 VL 系列 | `media_types = {'image', 'video'}`；构造参数 `image_min_pixels` / `image_max_pixels` / `video_min_pixels` / `video_max_pixels` / `video_total_pixels` / `fps` / `video_min_frames` / `video_max_frames` / `nframes` 透传给 `qwen_vl_utils` 做分辨率与抽帧控制，`None` 取其默认值；其中图片像素范围默认取 image processor 自身的 `size` 范围，避免 processor 二次缩放 |

```python
from twinkle.template import Qwen3_5Template

template = Qwen3_5Template(model_id='Qwen/Qwen3.5-4B', max_length=4096, fps=2.0)
```
