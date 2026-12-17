package io.github.modelscope.twinkle;

import io.github.modelscope.twinkle.config.ClientConfig;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.internal.ResponseMapper;
import io.github.modelscope.twinkle.model.ModelsClient;
import io.github.modelscope.twinkle.processor.ProcessorsClient;
import io.github.modelscope.twinkle.runs.TrainingRunsClient;
import io.github.modelscope.twinkle.sampler.SamplersClient;
import io.github.modelscope.twinkle.session.SessionManager;
import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.transport.OkHttpTransport;
import io.github.modelscope.twinkle.types.CapacityInfo;
import io.github.modelscope.twinkle.types.ServerCapabilities;

import java.time.Duration;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Entry point of the Twinkle Java SDK.
 *
 * <p>Construction creates one server-side session and starts the heartbeat;
 * every resource client shares the same transport and task resolver. Closing the
 * client is idempotent.
 */
public final class TwinkleClient implements AutoCloseable {

    private final HttpTransport transport;
    private final String configRoutePrefix;
    private final SessionManager session;
    private final TrainingRunsClient trainingRuns;
    private final ModelsClient models;
    private final SamplersClient samplers;
    private final ProcessorsClient processors;
    private final AtomicBoolean closed = new AtomicBoolean();
    private volatile ServerCapabilities cachedCapabilities;

    private TwinkleClient(Builder builder) {
        ClientConfig config = builder.config.build();
        this.transport = new OkHttpTransport(config);
        this.configRoutePrefix = config.routePrefix();
        SessionManager created;
        try {
            created = new SessionManager(
                    transport,
                    config.routePrefix(),
                    config.heartbeatInterval(),
                    builder.metadata,
                    builder.existingSessionId);
        } catch (RuntimeException | Error error) {
            transport.close();
            throw error;
        }
        this.session = created;
        TaskFuture future = new TaskFuture(transport, config.routePrefix(),
                TaskFuture.DEFAULT_TOTAL_TIMEOUT, config.retrieveTimeout());
        this.trainingRuns = new TrainingRunsClient(transport, config.routePrefix());
        this.models = new ModelsClient(transport, future);
        this.samplers = new SamplersClient(transport, future);
        this.processors = new ProcessorsClient(transport);
    }

    public static Builder builder() {
        return new Builder();
    }

    public String sessionId() {
        return session.sessionId();
    }

    /** The most recent heartbeat failure, if any. */
    public Optional<Throwable> lastHeartbeatFailure() {
        return session.lastHeartbeatFailure();
    }

    /** True once the server reported the session as unknown or expired. */
    public boolean sessionExpired() {
        return session.expired();
    }

    public TrainingRunsClient trainingRuns() {
        return trainingRuns;
    }

    public ModelsClient models() {
        return models;
    }

    public SamplersClient samplers() {
        return samplers;
    }

    public ProcessorsClient processors() {
        return processors;
    }

    public boolean healthCheck() {
        try {
            transport.get(configuredRoute("/healthz"), Map.of());
            return true;
        } catch (RuntimeException error) {
            return false;
        }
    }

    /**
     * Returns the server capabilities, cached after the first call.
     *
     */
    public ServerCapabilities serverCapabilities() {
        ServerCapabilities current = cachedCapabilities;
        if (current != null) {
            return current;
        }
        synchronized (this) {
            if (cachedCapabilities == null) {
                cachedCapabilities = ResponseMapper.serverCapabilities(JsonResults.object(
                        transport.get(configuredRoute("/get_server_capabilities"), Map.of()).body(),
                        "get_server_capabilities response"));
            }
            return cachedCapabilities;
        }
    }

    public CapacityInfo capacityInfo() {
        return ResponseMapper.capacityInfo(JsonResults.object(
                transport.get(configuredRoute("/capacity_info"), Map.of()).body(),
                "capacity_info response"));
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        RuntimeException failure = null;
        try {
            models.close();                 // release LoRA slots (<=5s) before closing session/transport
        } catch (RuntimeException error) {
            failure = error;
        } finally {
            try {
                session.close();
            } finally {
                transport.close();
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    private String configuredRoute(String endpoint) {
        return configRoutePrefix + endpoint;
    }

    /** Collects client options and validates them before construction. */
    public static final class Builder {

        private final ClientConfig.Builder config = ClientConfig.builder();
        private Map<String, ?> metadata = Map.of();
        private String existingSessionId;

        public Builder baseUrl(String value) {
            config.baseUrl(value);
            return this;
        }

        public Builder apiKey(String value) {
            config.apiKey(value);
            return this;
        }

        public Builder routePrefix(String value) {
            config.routePrefix(value);
            return this;
        }

        public Builder connectTimeout(Duration value) {
            config.connectTimeout(value);
            return this;
        }

        public Builder requestTimeout(Duration value) {
            config.requestTimeout(value);
            return this;
        }

        public Builder retrieveTimeout(Duration value) {
            config.retrieveTimeout(value);
            return this;
        }

        public Builder heartbeatInterval(Duration value) {
            config.heartbeatInterval(value);
            return this;
        }

        public Builder sessionMetadata(Map<String, ?> value) {
            metadata = value == null ? Map.of() : Map.copyOf(value);
            return this;
        }

        public Builder existingSessionId(String value) {
            existingSessionId = value;
            return this;
        }

        public TwinkleClient build() {
            return new TwinkleClient(this);
        }
    }
}
