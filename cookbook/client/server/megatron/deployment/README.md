# 3×8 H20 Runtime 部署

线上每台机器使用一个镜像、一条运行命令和一个平台对外端口。Gateway 运行 HTTP 转发和 Redis。Observability 运行 Collector、Mimir、Loki、Tempo 和 Grafana。GPU A 担任 Ray head，A/B/C 共享 checkpoint NAS。

| 机器 | Runtime 运行命令 | 平台端口与内网连接 |
| --- | --- | --- |
| Gateway | `exec /sbin/tini -- /usr/local/bin/twinkle-gateway /dashscope/caches/application/runtime-config/twinkle-gateway.env` | 对外 `9000`，Redis 内网 `6380`，上游为 GPU A 内网 `8000` |
| Observability | `exec /sbin/tini -- /usr/local/bin/twinkle-observability /dashscope/caches/application/runtime-config/twinkle-observability.env` | 对外 Grafana `3000`，Collector 内网 `4317` |
| GPU A/B/C | 成组验收用 `twinkle-runtime spectrum-group`，支持原地更新的入口见下文 | Rank 0 运行 Ray head 和 27B，Rank 1 运行 35B，Rank 2 运行小模型。探针端口 `9000`，Serve 内网端口 `8000` |

## 在构建机打包并推送

从仓库根目录执行。脚本用 `sudo docker` 登录仓库，构建和推送 `linux/amd64` 镜像。`all` 会在两个镜像都构建成功后推送。每次发布使用新版本标签，记录推送输出里的镜像 digest。镜像只包含公开代码和模板，Runtime 启动时读取部署现场的私有配置。

```bash
build_script=cookbook/client/server/megatron/deployment/build-and-push-cpu-images.sh
bash "$build_script" all 20261125-1
# 单独构建和推送
bash "$build_script" gateway 20261125-1
bash "$build_script" observability 20261125-1
```

镜像标签为 `twinkle-gateway-<版本>` 和 `twinkle-observability-<版本>`。脚本默认使用阿里云 Alpine 软件包镜像和 BuildKit 层缓存。可用 `ALPINE_MIRROR=` 采用基础镜像自带的软件包源。Docker Hub 镜像层下载慢时，可用 `DOCKERHUB_MIRROR=docker.m.daocloud.io bash "$build_script" all 20261125-1` 走镜像站。

## 创建和调试 CPU Runtime

1. 为 Gateway 和 Observability 分别创建 Runtime 版本，填写已推送的镜像、表中运行命令和端口。Gateway 的 HTTP 探针使用 `/health`，Observability 使用 `/api/health`。在研发部署启用调试模式。平台此时替换启动命令，登录容器后手动执行表中对应命令。
2. 需要使用应用级持久挂载时，在部署扩展配置中填写 `{"cache_volume":{"enabled":true,"scope":"application"}}`。平台在容器内挂载 `/dashscope/caches/application`。Runtime 配置文件放在各自应用卷的 `runtime-config`，只向所需运行用户开放读权限。真实地址和密钥填入部署现场的文件。
3. 从 [Gateway 配置示例](gateway.runtime.env.example) 创建私有配置。在 `TWINKLE_UPSTREAM` 填 GPU A 的内网 `IP:8000`，GPU 到位前可填模拟 HTTP 服务地址。Redis 的数据目录可放在已有 NFS 下的独立子目录，整个目录由一个 Redis 实例写入。两个 Redis 用户的密码分别配置。备份数据后再演练补机。
4. 从 [Observability 配置示例](observability.runtime.env.example) 创建私有配置。使用 Gateway 的内网 Redis 地址和独立只读用户。Observability 镜像以 UID 472 运行，配置对该用户可读，`OBS_DATA_DIR` 可写。调试阶段可用临时目录。生产用可重新挂载、支持 SQLite 和后端本地文件语义的持久卷。 [SQLite 网络文件系统说明](https://www.sqlite.org/useovernet.html)
5. Gateway 用真实或模拟上游验证鉴权头、流式响应及 Redis 重启回读。Observability 用测试 OTLP 标记验证日志、指标、trace 和快照。切出调试模式后，再验证单个关键进程退出时启动命令收尾、平台重拉和数据恢复。

## 模型与训练任务

[三机配置](../server_config_h20_3x8.yaml) 为每个通用 trainer 配置三个共享 LoRA 槽位。训练客户端在创建 adapter 时传 `task`，分类额外传 `num_labels`，调用 `forward_backward` 时使用对应任务。两个 0.6B 专用权重保留各自的加载方式，Embedding 使用 SentenceTransformer 池化，Reranker 对 yes/no 答案 token 做语言模型训练。

GPU C 的动态池为 9B 和 Gemma 4 E2B、E4B、12B Unified 配置了训练和采样路由。9B 用 Megatron 双卡训练，三个 Gemma 用 Transformers 单卡训练。四个模型的训练配置为单条样本 8192 token、单次请求合计 32768 token，采样上下文为 8192 token。四个 sampler 均使用纯文本 BF16 vLLM 并启用 LoRA，每个按需使用一张卡，空闲 900 秒后释放。C 上的 4B sampler 常驻占一张卡，其余七张由动态 trainer 和 sampler 共享。

该配置的训练句柄最长可用 10 小时。长训练按步数保存 checkpoint，在句柄到期前完成保存，之后创建新句柄从已保存的 checkpoint 续跑。

正式三机配置使用 `TWINKLE_MODEL_SNAPSHOT_ROOT` 指向 NAS 上本次发布的模型目录。发布端先按审核过的 ModelScope revision 核对已有快照，只下载缺失的版本。下载直接写 NAS 暂存目录，确认配置、权重索引和全部权重分片齐全后再发布目录。以 `Qwen/Qwen4-35B-A3B` 为例，该目录下用同名路径指向完整快照，trainer 与 sampler 使用同一个路径。切换前从三个 Rank 核对这些路径可读，缺失文件先补齐再发版。

设置 `TWINKLE_SERVER_URL` 和 `TWINKLE_SERVER_TOKEN` 后，从仓库根目录运行 `python cookbook/client/twinkle/seq_cls.py`，即可在 4B 上创建并更新 embedding、reranker、seq_cls 三个 adapter。每个 adapter 占一个槽位。

## Spectrum GPU 成组验收

GPU 镜像基于 ModelScope 1.40.3，训练和采样共用一个 Python 环境，固定 vLLM 0.33.0 和 Transformers 5.26.0。`pip check` 的输出用于诊断，候选镜像的发布以实际版本、关键导入和 Qwen4 预检为准。

```bash
bash cookbook/client/server/megatron/deployment/build-and-push-gpu-image.sh
```

构建机只用 CPU。脚本从当前 Git 提交构建，打印依赖版本，检查 vLLM 能为正式 Qwen4 配置找到已注册的模型实现并加载分词器，再用微型 Qwen4 验证一次参数更新。两项都通过后才推送 `-candidate` 标签。

构建预检还会检查 Server 配置和 OpenTelemetry 日志 handler。用候选镜像的 digest 在三机上跑实际业务后，再记录它对应的完整源码 SHA、Runtime 版本、YAML 摘要和模型快照版本。

Qwen4 sampler 按 [ms-swift #10680](https://github.com/modelscope/ms-swift/pull/10680) 的方式，在部署 YAML 中通过 `hf_overrides` 让 vLLM 0.33.0 选择已注册的 `Qwen4ExpForConditionalGeneration`。采样预检和服务使用同一份配置。

使用同一 Git 提交，在有两张空闲 H20 的测试机运行 `bash cookbook/client/server/megatron/deployment/build-and-push-gpu-image.sh --verify`。微型模型保留 Qwen4 的线性注意力、稀疏注意力、MoE 和 N-gram embedding。脚本在同两张卡上依次训练并保存 LoRA、用 vLLM 加载基础模型和训练出的 LoRA 采样、用 Megatron 复算生成 token 的 logprob。逐 token 绝对误差阈值为 0.15，同一段 LoRA 输出与训练后权重的误差还须小于与基础模型的误差。全部通过才会推正式标签。此模式验证算子和客户端链路。要验真实权重和生产四卡布局，用 `--verify-full`。默认分别使用 0、1 或 0 到 3 号卡，可通过 `QWEN4_GPU_DEVICES` 指定。构建验收通过 `MODELSCOPE_CACHE` 复用下载，正式部署从前文的 NAS 模型目录读取已验收快照。

Qwen4 训练进程使用 Transformers 5.26、固定版本的 mcore-bridge 和 FLA 0.5.2。35B sampler 使用官方 vLLM 包及模型自带的分词器。两者读同一份 Qwen4 权重，验收覆盖纯文本 BF16 采样和 LoRA rollout。

基础依赖默认用阿里云 PyPI 镜像，可以通过 `PIP_INDEX_URL` 切换。Transformers 5.26.0 和 Hugging Face Hub 2.4.0 默认从华为云 PyPI 镜像下载，构建日志会显示已下载字节数。可设置 `TRANSFORMERS_PIP_INDEX_URL` 切换这一层的源，例如 `https://pypi.org/simple`。同一构建机上的 BuildKit 会复用已下载的包和构建出来的 wheel。基础镜像中的 Ray 满足 Twinkle 要求时直接复用。三台 GPU 使用同一个镜像，Ray Client 诊断环境使用脚本打印的 Ray 版本。

1. GPU 镜像构建一次。为三实例成组部署创建一个 GPU Runtime，三个实例使用同一个已验收镜像 digest。每台都有 Qwen4 的 Megatron 训练环境和官方 vLLM 包。运行命令填 `exec /usr/local/bin/twinkle-runtime spectrum-group`，平台端口填 `9000`，探针填 `/healthz`。只将此探针交给平台。把 Serve `8000`、Ray 和 OTLP 留在授权的内网。
2. 创建一个成组部署，基数选 3，组数填 1。扩展配置开启 `{"cache_volume":{"enabled":true,"scope":"application"}}`。[GPU 私有配置模板](gpu-group.runtime.env.example) 中的变量可以填到部署环境变量，也可以放在应用卷的 `runtime-config/twinkle-gpu.env`。Redis URL 和 Grafana 必须指向同一个 Redis 和 key prefix，Grafana 使用独立的快照只读账户。验双机时同时把基数和 `TWINKLE_EXPECTED_RAY_NODES` 改为 2。
3. 先核对平台给的 Rank、Ray 的 24 张卡和三个节点的任务落点，再通过 Head 的 `/readyz` 检查业务路由。默认 [4B 验收配置](../server_config_h20_smoke.yaml) 把 Megatron 放 A，在 B 预热一个 vLLM 实例，C 参与 Ray 组网。使用 [3×8 正式模型配置](../server_config_h20_3x8.yaml) 时显式设置 `TWINKLE_SERVER_CONFIG`，单独验收各模型。
4. 运行客户端训练并对账。训练活跃时查 Grafana 的 **Current trainings**，打开对应 trace 的 `task_queue.execute`，通过 **Allocated GPU utilization** 或 **Allocated GPU memory** 查实际分配的卡。在同一次训练中保存训练和采样 checkpoint，用对应模型的 sampler 从共享卷加载采样权重。验收 9B 和三个 Gemma 时，分别验证首次请求触发启动、基础模型生成、加载训练导出的 LoRA 后生成，以及空闲释放。上传 ModelScope 时只使用获准的私有仓库。

### Ray Serve 入口指标

Head 提供私网发现接口时，填 `OBS_RAY_METRICS_DISCOVERY_URL`。成组 Runtime 默认关闭 Ray Dashboard，可在已授权的 Ray 会话中用 `ray.nodes()` 读取每个活跃节点的 `NodeManagerAddress` 和 `MetricsExportPort`，将地址列表填到 `OBS_RAY_METRICS_TARGETS`。从 Observability CPU 确认各节点的 `/metrics` 可达后重启 Observability Runtime。实例替换后回读地址和端口，必要时更新列表。

用并发 HTTP 请求确认 Mimir 中的 `ray_serve_request_router_fulfillment_time_ms_bucket{handle_source="PROXY"}` 有数据，Grafana 的 **Serve ingress wait p95** 和 **Serve ingress waits over 1 s** 随流量变化。Ray 路由等待和 Twinkle 计算队列分开核对。

### 三机原地更新

在正式模式下由稳定入口维护三个 Rank。一次安装后，纯代码发布只改应用卷上的发布清单，三个 Rank 在原容器里协调重启 Ray 和 Twinkle。依赖改变时走镜像发布。维护窗口先停收新训练，等待在途任务完成或保存 checkpoint。保留同一应用和原业务挂载。

发版命令可以在任何经确认读写**同一应用卷**的机器上执行。CPU 使用其他应用或地域的卷时，从 Spectrum 的实例管理进入 Rank 0 执行。初始化前从发布端写一个独立探针文件、从 GPU 读回，再删除探针。应用卷上的 Runtime 入口和发布目录只授权发布人员写入。

镜像包含启动器和拆包后的 `twinkle-kit`、`twinkle-server`、`twinkle-client`。从旧单包镜像升级时，先用上面的脚本构建和验证新镜像。首次切换为新版在 NAS 上使用新的发布目录，保留旧 Runtime 和发布清单供回退。下面的 `BASELINE_SHA` 和 `BASELINE_YAML` 指同一版已验收的完整 Git SHA 和部署配置。

```bash
release_root=/dashscope/caches/application/twinkle-release-v2
release_cli=cookbook/client/server/megatron/deployment/spectrum_release.py
baseline=$(python3 "$release_cli" --root "$release_root" stage "$BASELINE_SHA" --repo "$PWD" --config "$BASELINE_YAML")
python3 "$release_cli" --root "$release_root" init "$baseline"
```

三台使用同一镜像和同一条 Runtime 命令。平台探针填 `9000/healthz`，业务就绪查 Rank 0 的 `/readyz`。发布器从 NAS 选择该轮源码和配置。

```bash
exec python3 /twinkle/cookbook/client/server/megatron/deployment/spectrum_release.py --root /dashscope/caches/application/twinkle-release-v2 run
```

后续纯代码或 YAML 更新先用同镜像、候选代码和部署环境执行 `python -m twinkle_server check-config --config "$REVIEWED_YAML"`。把候选发布到 NAS，排空业务后切换。

```bash
candidate=$(python3 "$release_cli" --root "$release_root" stage "$REVIEWED_SHA" --repo "$PWD" --config "$REVIEWED_YAML")
python3 "$release_cli" --root "$release_root" switch "$candidate" --drained
```

`switch` 等三个 Rank 报告旧进程已停，再下发本轮发布代次。Rank 0 检查来自同一 Head 启动轮次的三个 Ray 成员及 GPU 数后才启动 Server。脚本等三个 Rank 回报和 Head `/readyz`，随后需用真实 SDK 跑训练、checkpoint 保存与恢复、采样，并确认 Redis、Grafana。Worker 替换时读取当前发布代次，Head 替换时创建新的启动轮次，Worker 重新加入。

用 `python3 "$release_cli" --root "$release_root" status` 查看进度。排空后的回退命令为 `python3 "$release_cli" --root "$release_root" rollback --drained`。停止阶段超时会保留停止状态，不发布候选。排查后重跑 `switch` 可继续，或用 `rollback` 恢复停止前的版本。启动阶段超时保持停收，核对 Rank 日志后回退。控制端中断时也可从清单状态继续。

依赖更新也在现有部署上进行。排空后用 `stop --drained` 停稳三 Rank，再更新 Runtime。核对新实例已挂载同一个应用卷、读取同一个停止代次后执行 `switch`。回退依赖时恢复上一 Runtime 与对应的源码清单。GPU 池只容纳一组时，提交更新前核对更新策略能先释放旧组。

验收组的旧版本持续启动失败时，确认排空后执行 `python3 "$release_cli" --root "$release_root" stop --drained`。三个 Rank 停止 Ray 和训练进程，平台保留原容器和 NAS。快照和 YAML 校验通过后，执行 `switch "$candidate" --drained` 恢复服务。
