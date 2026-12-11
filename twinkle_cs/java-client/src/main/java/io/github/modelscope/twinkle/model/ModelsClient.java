package io.github.modelscope.twinkle.model;

import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;

import java.time.Duration;

/** Opens remote training model clients and owns their release registry. */
public final class ModelsClient implements AutoCloseable {

    private static final Duration RELEASE_BUDGET = Duration.ofSeconds(5);

    private final HttpTransport transport;
    private final TaskFuture future;
    private final TrainingReleases releases = new TrainingReleases();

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
        return new ModelClient(transport, future, modelId, releases);
    }

    /** Releases every training this client registered; called by {@code TwinkleClient.close()}. */
    @Override
    public void close() {
        releases.close(transport, future, RELEASE_BUDGET);
    }
}
