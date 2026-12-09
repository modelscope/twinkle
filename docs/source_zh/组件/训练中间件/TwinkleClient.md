# TwinkleClient 客户端

`TwinkleClient` 是与 Twinkle REST API 交互的 Python 客户端，管理会话、训练任务和检查点。

## 初始化

```python
from twinkle_client import init_twinkle_client

client = init_twinkle_client(
    base_url='http://localhost:8000',   # 不传读 TWINKLE_SERVER_URL
    api_key='your-api-key',             # 不传读 TWINKLE_SERVER_TOKEN
    route_prefix='/twinkle',            # API 路由前缀
    session_heartbeat_interval=10,      # 心跳间隔（秒）
    session_metadata={'user': 'alice'}, # 可选的会话元数据
)
```

`init_twinkle_client` 调用 `TwinkleClient.connect(...)`：把 `base_url` 与 `api_key` 写入共享上下文（之后创建的客户端对象自动使用），向服务端 `create_session` 创建会话并把 `session_id` 绑定到上下文，后续请求在 `X-Twinkle-Session-Id` 头里携带它；最后启动后台线程，每 `session_heartbeat_interval` 秒 touch 一次会话。`TwinkleClient` 的构造函数只接收已连接的 `transport`，需要自定义连接过程时再直接使用。

## 组件工厂

客户端上的工厂方法把 `transport` 显式注入组件，使组件绑定到该客户端而不是共享上下文：

```python
model = client.model('Qwen/Qwen3.5-4B')                       # MultiLoraTransformersModel
sampler = client.sampler('Qwen/Qwen3.5-4B')                   # vLLMSampler，构造即向服务端发创建请求
dataset = client.dataset('LazyDataset', rows)                # 第一个参数是 twinkle_client.dataset 中的类名或类
dataloader = client.dataloader(dataset, batch_size=4)
```

## 健康检查

```python
is_healthy = client.health_check()  # 返回 True/False
capabilities = client.get_server_capabilities()  # 支持的模型
```

## 训练任务

```python
# 列出训练任务
runs = client.list_training_runs(limit=20, offset=0)

# 带分页游标列出
runs, cursor = client.list_training_runs_with_cursor(limit=20)

# 获取特定任务
run = client.get_training_run(run_id='run_abc123')

# 按基础模型查找
qwen_runs = client.find_training_run_by_model('Qwen/Qwen3.5-4B')
```

## 检查点

```python
# 列出训练任务的检查点
checkpoints = client.list_checkpoints(run_id='run_abc123')

# 获取检查点路径
parsed = client.get_checkpoint_path(run_id, checkpoint_id)
# parsed.path         → 文件系统路径
# parsed.twinkle_path → twinkle:// URI

# 获取最新检查点（用于恢复训练）
latest_path = client.get_latest_checkpoint_path(run_id)

# 删除检查点
client.delete_checkpoint(run_id, checkpoint_id)
```

## 容量与权重信息

```python
# LoRA 容量
capacity = client.get_capacity_info()
# capacity.max_loras, capacity.used_loras, capacity.free_loras

# 权重元数据
info = client.get_weights_info('twinkle://run_id/weights/checkpoint')
# info.base_model, info.is_lora, info.lora_rank
```

## 清理

SDK 会在脚本正常退出或离开 `with` 时自动释放此 Client 创建的训练句柄。Notebook 中可以调用 `client.close()` 提前释放。Client 会短暂等待释放结果，然后停止心跳并关闭连接。服务端等已受理的训练请求和 checkpoint 保存结束后再回收资源。进程被强制终止时，服务端按租约回收训练资源。
