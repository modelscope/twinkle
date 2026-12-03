# Plugin

Twinkle 的组件可以从外部传入：类、实例、注册名称，或从 ModelScope / Hugging Face 社区下载的插件。

| 组件 | 支持的传入方式 | 是否支持普通函数 |
|---|---|---|
| `Preprocessor` / `Filter` | Hub 插件 / 类 / 实例 / 类名 | 是（`dataset.map` / `filter` 直接收 callable） |
| `Patch` | Hub 插件 / 类 / 实例 / 类名 | `apply_patch` 可以；`apply_context` 需要 `unpatch`，必须是 `Patch` 子类 |
| `Loss` | Hub 插件 / 类 / 实例 / 类名 | 否（`calculate_loss` 要求 `Loss` 实例） |
| `InputProcessor` | Hub 插件 / 类 / 实例 / 类名 | 模型侧否（forward 前要求 `InputProcessor` 实例）；`DataLoader.set_processor` 可以，函数直接作 `collate_fn` |
| `Metric` | Hub 插件 / 类 / 实例 / 类名 | 否（需要 `accumulate` / `calculate` / `reset`） |
| `Template` | Hub 插件 / 类 / 实例 / 类名 | 否 |
| `Optimizer` / `LRScheduler` | Hub 插件 / 类 / 实例 / 类名 | 否 |

名称解析顺序：先在对应组件模块里找同名类（如 `twinkle.loss`、`twinkle.module.scheduler`，调度器还查 `torch.optim.lr_scheduler`），找不到再按插件加载。

## 编写插件

支持函数的组件可以直接传一个函数：

```python
def my_custom_preprocessor(row):
    return ...

dataset.map(my_custom_preprocessor)
```

要上传到 Hub 供后续下载，就必须继承对应基类——插件加载只认模块里**定义**的基类子类（`__module__` 匹配），仅仅 import 进来的类不算。以 `Preprocessor` 为例：

```python
# __init__.py
from twinkle.preprocessor import Preprocessor

class CustomPreprocessor(Preprocessor):

    def __call__(self, row):
        # 自定义逻辑
        return ...
```

插件目录里放 `__init__.py`（在其中定义插件类）与说明用的 `README.md`，即可按 Hub id 使用：

```python
# 假设 model-id 为 MyGroup/CustomPreprocessor
dataset.map('ms://MyGroup/CustomPreprocessor')
dataset.map('hf://MyGroup/CustomPreprocessor')
```

本地 `.py` 文件或含 `__init__.py` 的目录也可以直接作为插件源传入。同一个插件只导入一次并缓存，重复加载或加载多个插件不会互相覆盖模块名。

## 服务安全

Twinkle 支持服务化训练，从客户端加载插件或 callable 对服务器有风险。`TWINKLE_TRUST_REMOTE_CODE=0`（默认 `1`）开启安全模式：

```python
import os
os.environ['TWINKLE_TRUST_REMOTE_CODE'] = '0'
```

安全模式下拒绝两类输入：`hf://` / `ms://` 插件下载；远程调用参数里的 callable 或类（`check_unsafe`）。本地路径是用户自己机器上给出的文件，不经过这个开关。模板加载 processor 时的 `trust_remote_code` 默认值也取这个环境变量。
