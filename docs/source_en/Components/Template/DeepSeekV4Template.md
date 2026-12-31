# DeepSeek-V4 Template

`DeepseekV4Template` provides native encoding for DeepSeek V4: it overrides `apply_chat_template` with the model's own chat template encoding protocol (`deepseek_v4_encoding`, bundled with twinkle) and supports thinking mode and DSML tool-call blocks.

```python
from twinkle.template import DeepseekV4Template

template = DeepseekV4Template(
    model_id='deepseek-ai/DeepSeek-V4',
    enable_thinking=True,         # Enable thinking mode; off by default when not passed
    max_length=8192,
)
```

The constructor arguments are the same as the `Template` base class. `tool_call_stop` returns the closing marker of a DSML tool-call block: one reply ends at a block, not at a single call. If the model directory contains a custom `encoding/encoding_dsv4.py`, it is loaded first; otherwise the bundled version is used.

## Template mapping

| Template | Used for | Difference from the base class |
|---|---|---|
| `Template` | Text-only models | `tokenizer.apply_chat_template`; the inference segment is delimited by `<think>`-style markers |
| `DeepseekV4Template` | DeepSeek V4 | Custom DSML encoding, native thinking-mode switch, multi-token EOS |
| `Qwen3_5Template` | Qwen3.5 VL series | `media_types = {'image', 'video'}`; the constructor arguments `image_min_pixels` / `image_max_pixels` / `video_min_pixels` / `video_max_pixels` / `video_total_pixels` / `fps` / `video_min_frames` / `video_max_frames` / `nframes` are passed through to `qwen_vl_utils` to control resolution and frame sampling, and `None` takes its default value, except that the image pixel range defaults to the image processor's own `size` range so the processor does not resize a second time |

```python
from twinkle.template import Qwen3_5Template

template = Qwen3_5Template(model_id='Qwen/Qwen3.5-4B', max_length=4096, fps=2.0)
```
