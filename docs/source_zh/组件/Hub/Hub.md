# Hub

Hub 组件提供对模型和数据集仓库的统一访问，同时支持魔搭和 Hugging Face。资源名带 `ms://` 或 `hf://` 前缀时按前缀选择仓库，不带前缀默认魔搭。

```python
from twinkle.hub import HubOperation

# 下载模型，返回本地目录
model_dir = HubOperation.download_model('Qwen/Qwen3.5-4B')
model_dir = HubOperation.download_model('hf://Qwen/Qwen3.5-4B')
# 只下载配置与分词器文件，跳过权重
config_dir = HubOperation.download_model('Qwen/Qwen3.5-4B', ignore_model=True)

# 读取数据集
dataset = HubOperation.load_dataset('swift/self-cognition', subset_name='default', split='train')

# 上传模型目录
HubOperation.push_to_hub(repo_id='my-org/my-model', folder_path='./my-model', private=False)
# 以私有仓库上传 checkpoint 目录，返回 commit id
commit_id = HubOperation.upload_checkpoint(repo_id, folder_path, token, report)
```

`HubOperation` 是入口，按资源名前缀分发到 `MSHub` 或 `HFHub`，两者的同名方法签名一致，也可以直接使用：

- `download_model(model_id_or_path, revision=None, download_model=True, ignore_patterns=None, token=None, **kwargs)`：本地路径直接返回；`download_model=False` 或 `ignore_model=True` 时跳过权重文件，适合只读取 config 与 tokenizer。
- `load_dataset(dataset_id, subset_name, split, streaming=False, revision=None, **kwargs)`：返回 datasets 库的 Dataset。
- `push_to_hub(repo_id, folder_path, path_in_repo=None, commit_message=None, commit_description=None, token=None, private=False, revision='master', ignore_patterns=None)`：推送模型目录。
- `create_model_repo(repo_id, token=None, private=False)`：创建仓库。
- `async_push_to_hub(...)` 与 `wait_for(repo_ids=None)`：异步推送与等待完成。
- `upload_checkpoint(repo_id, folder_path, token, report)`：以私有仓库推送 checkpoint 目录并返回 commit id，`report` 是进度回调；Hugging Face 路径不支持逐字节进度。

认证：魔搭推送前调用 `MSHub.try_login(token)`，`token` 为 None 时读环境变量 `MODELSCOPE_API_TOKEN`，没有 token 则登录失败并报错；Hugging Face 的 token 由 `huggingface_hub` 库自行读取。设置 `TWINKLE_FORBID_HF` 为非 `0` 时，`hf://` 资源名直接报错，避免在无外网环境中卡住。

> Hub 被 Dataset、Model 和其他组件内部使用。你也可以直接使用它进行自定义的下载/上传工作流。
