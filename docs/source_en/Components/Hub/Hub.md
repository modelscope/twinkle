# Hub

The Hub component provides unified access to model and dataset repositories, supporting both ModelScope and Hugging Face. When a resource name carries an `ms://` or `hf://` prefix, the prefix selects the repository; without a prefix, ModelScope is the default.

```python
from twinkle.hub import HubOperation

# Download the model; returns the local directory
model_dir = HubOperation.download_model('Qwen/Qwen3.5-4B')
model_dir = HubOperation.download_model('hf://Qwen/Qwen3.5-4B')
# Download only the config and tokenizer files, skipping the weights
config_dir = HubOperation.download_model('Qwen/Qwen3.5-4B', ignore_model=True)

# Load the dataset
dataset = HubOperation.load_dataset('swift/self-cognition', subset_name='default', split='train')

# Upload a model directory
HubOperation.push_to_hub(repo_id='my-org/my-model', folder_path='./my-model', private=False)
# Upload a checkpoint directory as a private repository; returns the commit id
commit_id = HubOperation.upload_checkpoint(repo_id, folder_path, token, report)
```

`HubOperation` is the entry point. It dispatches by resource-name prefix to `MSHub` or `HFHub`. The two expose methods with the same names and signatures, and can also be used directly:

- `download_model(model_id_or_path, revision=None, download_model=True, ignore_patterns=None, token=None, **kwargs)`: a local path is returned as is. With `download_model=False` or `ignore_model=True`, weight files are skipped, which suits reading only the config and tokenizer.
- `load_dataset(dataset_id, subset_name, split, streaming=False, revision=None, **kwargs)`: returns a Dataset from the datasets library.
- `push_to_hub(repo_id, folder_path, path_in_repo=None, commit_message=None, commit_description=None, token=None, private=False, revision='master', ignore_patterns=None)`: pushes a model directory.
- `create_model_repo(repo_id, token=None, private=False)`: creates a repository.
- `async_push_to_hub(...)` and `wait_for(repo_ids=None)`: asynchronous push and waiting for completion.
- `upload_checkpoint(repo_id, folder_path, token, report)`: pushes a checkpoint directory as a private repository and returns the commit id. `report` is a progress callback. The Hugging Face path does not support byte-level progress.

Authentication: before pushing to ModelScope, call `MSHub.try_login(token)`. When `token` is None, the `MODELSCOPE_API_TOKEN` environment variable is read; with no token, login fails and raises an error. The Hugging Face token is read by the `huggingface_hub` library itself. When `TWINKLE_FORBID_HF` is set to a value other than `0`, an `hf://` resource name raises an error directly, which avoids hanging in environments without external network access.

> Hub is used internally by Dataset, Model, and other components. You can also use it directly for custom download/upload workflows.
