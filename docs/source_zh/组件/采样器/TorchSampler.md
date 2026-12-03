# TorchSampler

`twinkle.sampler` 不再提供 `TorchSampler`，旧的 `from twinkle.sampler import TorchSampler` 导入已不可用。

服务端的 `sampler_type: torch` 仍是合法取值，但它构造的是 [TransformersSampler](TransformersSampler.md)（HF transformers 引擎），见 `twinkle_server/sampler/app.py` 的 `SAMPLER_SELECTOR`。

{ref}`客户端 GRPO 示例 <client-async-grpo>`使用 [vLLMSampler](vLLMSampler.md) 采样。