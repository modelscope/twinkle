# TorchSampler

`twinkle.sampler` no longer provides `TorchSampler`, and the old `from twinkle.sampler import TorchSampler` import is no longer available.

`sampler_type: torch` is still a valid value on the server, but it constructs [TransformersSampler](TransformersSampler.md) (the HF transformers engine). See `SAMPLER_SELECTOR` in `twinkle_server/sampler/app.py`.

{ref}`client-side GRPO example <client-async-grpo>` samples with [vLLMSampler](vLLMSampler.md).
