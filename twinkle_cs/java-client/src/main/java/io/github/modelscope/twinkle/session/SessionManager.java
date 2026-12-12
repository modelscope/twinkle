package io.github.modelscope.twinkle.session;

import com.google.gson.JsonElement;
import io.github.modelscope.twinkle.exception.TwinkleServiceException;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.transport.HttpTransport;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Creates the server-side session and keeps it alive.
 *
 * <p>The 5.0 server expires sessions and answers the heartbeat with 404 for an
 * unknown one. That is recorded as {@link #expired()} and exposed through
 * {@link #lastHeartbeatFailure()} instead of being swallowed, so a caller can
 * reconnect rather than fail later with an unrelated 404.
 */
public final class SessionManager implements AutoCloseable {

    private static final Logger LOG = Logger.getLogger(SessionManager.class.getName());

    private final HttpTransport transport;
    private final String routePrefix;
    private final ScheduledExecutorService executor;
    private final String sessionId;
    private final AtomicReference<Throwable> lastFailure = new AtomicReference<>();
    private final AtomicBoolean closed = new AtomicBoolean();
    private volatile boolean expired;

    public SessionManager(HttpTransport transport, String routePrefix, Duration interval,
                          Map<String, ?> metadata, String existingSessionId) {
        this.transport = transport;
        this.routePrefix = routePrefix;
        this.sessionId = existingSessionId == null || existingSessionId.isBlank()
                ? create(metadata)
                : existingSessionId;
        transport.setSessionId(sessionId);
        this.executor = Executors.newSingleThreadScheduledExecutor(runnable -> {
            Thread thread = new Thread(runnable, "TwinkleSessionHeartbeat");
            thread.setDaemon(true);
            return thread;
        });
        long delay = Math.max(1L, interval.toMillis());
        // Python touches the session immediately, then waits; a zero initial delay matches that.
        executor.scheduleAtFixedRate(this::heartbeat, 0L, delay, TimeUnit.MILLISECONDS);
    }

    public String sessionId() {
        return sessionId;
    }

    /** True once the server reported the session as unknown or expired. */
    public boolean expired() {
        return expired;
    }

    /** The most recent heartbeat failure, cleared after a successful beat. */
    public Optional<Throwable> lastHeartbeatFailure() {
        return Optional.ofNullable(lastFailure.get());
    }

    private String create(Map<String, ?> metadata) {
        Map<String, Object> body = new LinkedHashMap<>();
        if (metadata != null) {
            body.put("metadata", metadata);
        }
        JsonElement response = transport.post(routePrefix + "/create_session", body).body();
        String id = JsonResults.string(JsonResults.object(response, "create_session response"), "session_id");
        if (id == null || id.isBlank()) {
            throw new IllegalStateException("Server did not return a session_id");
        }
        return id;
    }

    private void heartbeat() {
        if (closed.get()) {
            return;
        }
        try {
            transport.post(routePrefix + "/session_heartbeat", Map.of("session_id", sessionId));
            lastFailure.set(null);
        } catch (TwinkleServiceException error) {
            lastFailure.set(error);
            if (error.statusCode() == 404) {
                expired = true;
                LOG.warning(() -> "Twinkle session expired: " + sessionId);
                executor.shutdown();        // session is gone: stop all further heartbeats
            } else {
                LOG.log(Level.WARNING, "Twinkle session heartbeat failed", error);
            }
        } catch (RuntimeException error) {
            lastFailure.set(error);
            LOG.log(Level.WARNING, "Twinkle session heartbeat failed", error);
        }
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        executor.shutdownNow();
        try {
            executor.awaitTermination(2, TimeUnit.SECONDS);
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
        }
    }
}
