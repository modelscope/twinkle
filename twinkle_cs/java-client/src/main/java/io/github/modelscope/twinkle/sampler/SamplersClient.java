package io.github.modelscope.twinkle.sampler;

import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;

/** Opens remote sampler clients. */
public final class SamplersClient {

    private final HttpTransport transport;
    private final TaskFuture future;

    public SamplersClient(HttpTransport transport, String routePrefix) {
        this(transport, new TaskFuture(transport, routePrefix));
    }

    public SamplersClient(HttpTransport transport, TaskFuture future) {
        this.transport = transport;
        this.future = future;
    }

    /** Creates the server-side sampler; this constructor performs the create request. */
    public SamplerClient open(String modelId) {
        return new SamplerClient(transport, future, modelId);
    }
}
