# Twinkle Installation

| What you want to do | How to install |
| --- | --- |
| Train or run inference on a local GPU | `pip install twinkle-kit` |
| Use the Python SDK to connect to a remote service | See the source installation below |
| Deploy the HTTP service yourself | See the source installation below |

## Source installation

```shell
git clone https://github.com/modelscope/twinkle.git
cd twinkle
pip install -e .                                                        # local training and inference
pip install -e . -e ./twinkle_cs/client                                 # Python SDK, provides twinkle-auto
pip install -e . -e ./twinkle_cs/server                                 # HTTP server, provides twinkle-server
pip install -e '.[test]' -e ./twinkle_cs/client -e ./twinkle_cs/server  # develop all three packages
```

If you use Swift templates or Swift model loaders, also install a matching version of `ms-swift`.



## Docker image

You can also use our prebuilt Docker image:

```text
modelscope-registry.cn-hangzhou.cr.aliyuncs.com/modelscope-repo/modelscope:twinkle-1.0.0.dev
```

## Client installation

If you need to use the Twinkle Client for remote training, you can use our one-step install script:

```shell
# Mac or Linux
sh INSTALL_CLIENT.sh
# Windows, Open with PowerShell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\INSTALL_CLIENT.ps1
```

The script downloads or reuses conda and creates a virtual environment named `twinkle-client`. This environment can be used for remote training directly.

## Megatron dependency installation

If you need to install the Megatron-related dependencies, use the following script:

```shell
sh INSTALL_MEGATRON.sh
```

## Supported hardware

| Hardware | Notes |
|--------------------------|-----------------------------|
| GPU A10/A100/H100/RTX series and similar |  |
| GPU T4/V100 and similar | bfloat16 and Flash-Attention not supported |
| Ascend NPU | Some operators not supported |
| Kunlunxin XPU (P800) | Supported through the cuda-alike route; some operators are fp16 only, see [XPU Support](XPU-Support.md) |
| PPU | Supported |
| CPU | Supports some components, such as dataset and dataloader |
