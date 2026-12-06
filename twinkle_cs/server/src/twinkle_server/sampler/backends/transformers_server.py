# Copyright (c) ModelScope Contributors. All rights reserved.
"""Server-side transformers (``torch`` / pt) backend wrapper.

The server's ``/twinkle/sample_stream`` handler drives streaming through the actor method
``sample_stream_to_queue`` (see ``twinkle_handlers.py``): the bridge must run INSIDE the
sampler actor process, because that is where the ``sample_stream`` generator lives.
``vLLMSampler`` declares that bridge itself; ``TransformersSampler`` exposes only the
``sample_stream`` generator, so constructing the bare class for the ``torch`` backend left
the streaming handler calling a method the actor does not have -- the request answered
HTTP 200 with a single error event and zero token deltas.

This wrapper supplies the missing bridge with the shared generic helper
(``twinkle.utils.streaming.stream_to_queue``), the very body ``vLLMSampler`` uses.
Generation itself stays in the untouched ``TransformersSampler`` / ``TransformersEngine``
(``TextIteratorStreamer``, true incremental yield). Mirrors the ``vllm_async`` /
``sglang_async`` wrapper pattern: the server owns its backend construction seam.
"""

from twinkle import remote_class
from twinkle.sampler import TransformersSampler


@remote_class()
class ServerTransformersSampler(TransformersSampler):
    def sample_stream_to_queue(self, queue, inputs, sampling_params=None, adapter_name="", adapter_path=None):
        """Push streaming deltas to a cross-process Ray queue."""
        from twinkle.utils.streaming import stream_to_queue

        stream_to_queue(self, queue, inputs, sampling_params, adapter_name, adapter_path)
