# DeepSeek-V4 GRPO LoRA 权重离线转换


用 vLLM-Ascend  `deepseek_v4_ascend.py` 保存的 LoRA checkpoint进行vllm 推理时，先运行此脚本转换权重。

## 使用方法

在训练环境中设置以下路径，然后运行脚本。

- `MODEL_DIR` 指向训练时使用的 BF16 基模目录。
- `CHECKPOINT` 指向要评测的 checkpoint 目录，例如 `step-100`。
- `VLLM_ADAPTER` 指定新的输出目录。该目录已存在时，脚本会报错退出。

```bash
export MODEL_DIR=/path/to/DeepSeek-V4-Flash-BF16
export CHECKPOINT=/path/to/output/colocate/step-100
export VLLM_ADAPTER=/path/to/export/step-100-vllm

python - <<'PY'
import json
import os
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import DeepseekV4Config, DeepseekV4ForCausalLM

from twinkle.model.transformers.weight_converters import create_weight_converter

src = Path(os.environ['CHECKPOINT'])
dst = Path(os.environ['VLLM_ADAPTER'])
config = DeepseekV4Config.from_pretrained(os.environ['MODEL_DIR'], local_files_only=True)
converter = create_weight_converter(config, None)
if converter is None:
    raise ValueError('Expected an unquantized DeepSeek-V4 model.')

adapter = LoraConfig.from_pretrained(str(src), local_files_only=True)
with torch.device('meta'):
    model = get_peft_model(DeepseekV4ForCausalLM(config), adapter)

weights = load_file(src / 'adapter_model.safetensors', device='cpu')
layouts = converter.adapter_layouts(model)
converted = {
    name: tensor.contiguous()
    for name, tensor in converter.convert_adapter(weights.items(), expert_adapters=layouts)
}
if not converted or len(converted) != len(weights):
    raise ValueError('Empty adapter or duplicate output keys.')

raw = json.loads((src / 'adapter_config.json').read_text(encoding='utf-8'))
output_config = converter.convert_adapter_config(raw)
dst.mkdir(parents=True, exist_ok=False)
save_file(converted, dst / 'adapter_model.safetensors')
(dst / 'adapter_config.json').write_text(json.dumps(output_config, indent=2), encoding='utf-8')
print(f'Exported {len(converted)} tensors to {dst}')
PY
```

评测时将 `adapter_path` 设为 `$VLLM_ADAPTER`。续训时仍使用原始目录 `--resume "$CHECKPOINT"`。
