# Plugin

Twinkle components can be passed in from outside: as classes, instances, registered names, or plugins downloaded from the ModelScope / Hugging Face community.

| Component | Accepted forms | Plain functions supported |
|---|---|---|
| `Preprocessor` / `Filter` | Hub plugin / class / instance / class name | Yes (`dataset.map` / `filter` take callables directly) |
| `Patch` | Hub plugin / class / instance / class name | `apply_patch` works; `apply_context` needs `unpatch`, so it must be a `Patch` subclass |
| `Loss` | Hub plugin / class / instance / class name | No (`calculate_loss` requires a `Loss` instance) |
| `InputProcessor` | Hub plugin / class / instance / class name | No on the model side (an `InputProcessor` instance is required before forward); `DataLoader.set_processor` works, with the function used directly as `collate_fn` |
| `Metric` | Hub plugin / class / instance / class name | No (needs `accumulate` / `calculate` / `reset`) |
| `Template` | Hub plugin / class / instance / class name | No |
| `Optimizer` / `LRScheduler` | Hub plugin / class / instance / class name | No |

Name resolution order: first look for a class with the same name in the corresponding component module (e.g. `twinkle.loss`, `twinkle.module.scheduler`; schedulers are also looked up in `torch.optim.lr_scheduler`), and only if that fails load it as a plugin.

## Writing plugins

For components that support functions, pass a function directly:

```python
def my_custom_preprocessor(row):
    return ...

dataset.map(my_custom_preprocessor)
```

To upload to the Hub for later download, you must subclass the corresponding base class: plugin loading only recognizes subclasses of the base class that are **defined** in the module (`__module__` must match); a class that is merely imported does not count. Taking `Preprocessor` as an example:

```python
# __init__.py
from twinkle.preprocessor import Preprocessor

class CustomPreprocessor(Preprocessor):

    def __call__(self, row):
        # custom logic
        return ...
```

Put `__init__.py` (with the plugin class defined in it) and a `README.md` for documentation into the plugin directory, and it can be used by Hub id:

```python
# assume the model-id is MyGroup/CustomPreprocessor
dataset.map('ms://MyGroup/CustomPreprocessor')
dataset.map('hf://MyGroup/CustomPreprocessor')
```

A local `.py` file or a directory containing `__init__.py` can also be passed directly as a plugin source. Each plugin is imported only once and cached; loading it repeatedly or loading several plugins does not make them overwrite each other's module names.

## Service security

Twinkle supports serving training, and loading plugins or callables from the client is a risk to the server. `TWINKLE_TRUST_REMOTE_CODE=0` (default `1`) turns on safe mode:

```python
import os
os.environ['TWINKLE_TRUST_REMOTE_CODE'] = '0'
```

Safe mode rejects two kinds of input: `hf://` / `ms://` plugin downloads; and callables or classes in remote call arguments (`check_unsafe`). A local path is a file given on the user's own machine and does not go through this switch. The default value of `trust_remote_code` when the template loads a processor is also taken from this environment variable.
