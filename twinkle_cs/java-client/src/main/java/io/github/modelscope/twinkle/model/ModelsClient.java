package io.github.modelscope.twinkle.model;

import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;

/** Opens remote training model clients. */
public final class ModelsClient {

    private final HttpTransport transport;
    private final TaskFuture future;

    public ModelsClient(HttpTransport transport, String routePrefix) {
        this(transport, new TaskFuture(transport, routePrefix));
    }

    public ModelsClient(HttpTransport transport, TaskFuture future) {
        this.transport = transport;
        this.future = future;
    }

    /**
     * Returns a model client bound to {@code modelId}.
     *
     * <p>No request is sent here: the 5.0 model handle is created lazily on the
     * first operation so an unreachable handshake surfaces from that operation
     * rather than from construction.
     */
    public ModelClient open(String modelId) {
        return new ModelClient(transport, future, modelId);
    }
}
