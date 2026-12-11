# Copyright (c) ModelScope Contributors. All rights reserved.
"""Server wrapper adding the method-concurrency ceiling the plain SGLangSampler does not declare; the server stays a
stateless execution device.
"""
from twinkle import remote_class
from twinkle.sampler import SGLangSampler
from twinkle.sampler.vllm_sampler.vllm_sampler import SAMPLER_MAX_CONCURRENCY


@remote_class(max_concurrency=SAMPLER_MAX_CONCURRENCY)
class ServerSGLangSampler(SGLangSampler):
    pass
