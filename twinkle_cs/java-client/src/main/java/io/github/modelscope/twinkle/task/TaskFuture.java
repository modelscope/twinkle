package io.github.modelscope.twinkle.task;

import com.google.gson.JsonElement;
import io.github.modelscope.twinkle.exception.TaskCancelledException;
import io.github.modelscope.twinkle.exception.TaskFailedException;
import io.github.modelscope.twinkle.exception.TaskRecordLostException;
import io.github.modelscope.twinkle.exception.TaskWaitTimeoutException;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.exception.TwinkleServiceException;
import io.github.modelscope.twinkle.exception.TwinkleTransportException;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.transport.TransportResponse;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.function.Consumer;

/**
 * Resolves a submitted task to its terminal result.
 *
 * <p>This is the Java translation of the Python client's {@code _future.py}:
 * a submit reply that is already terminal resolves without an extra request
 * (the inline fast path); otherwise the client long-polls
 * {@code /twinkle/retrieve_future}. A 404 for a whole run of attempts means the
 * state layer lost the record; 408/5xx and connection failures are retried with
 * backoff; a caller interrupt asks the server to cancel the not-yet-started task.
 */
public final class TaskFuture {

    /** The client's own willingness to wait; independent of any server timeout. */
    public static final Duration DEFAULT_TOTAL_TIMEOUT = Duration.ofHours(2);
    public static final Duration DEFAULT_RETRIEVE_TIMEOUT = Duration.ofSeconds(90);

    private static final int NOT_FOUND_RETRY_MAX = 3;
    private static final int TRANSPORT_RETRY_MAX = 5;

    private final HttpTransport transport;
    private final String routePrefix;
    private final Duration totalTimeout;
    private final Duration retrieveTimeout;

    public TaskFuture(HttpTransport transport, String routePrefix) {
        this(transport, routePrefix, DEFAULT_TOTAL_TIMEOUT, DEFAULT_RETRIEVE_TIMEOUT);
    }

    public TaskFuture(HttpTransport transport, String routePrefix, Duration totalTimeout, Duration retrieveTimeout) {
        this.transport = transport;
        this.routePrefix = routePrefix == null ? "" : routePrefix;
        this.totalTimeout = totalTimeout;
        this.retrieveTimeout = retrieveTimeout;
    }

    public Duration totalTimeout() {
        return totalTimeout;
    }

    /** Waits for the task in {@code submit}, returning its {@code result} (may be null). */
    public JsonElement await(TransportResponse submit) {
        return await(submit, null, totalTimeout, false);
    }

    /**
     * Waits for the task in {@code submit}.
     *
     * @param submit     the submit endpoint's reply
     * @param onProgress optional progress listener; when present, polling carries
     *                   {@code after_progress} and only newer snapshots are reported
     * @return the terminal {@code result}, possibly {@code null} for void operations
     */
    public JsonElement await(TransportResponse submit, Consumer<UploadProgress> onProgress) {
        return await(submit, onProgress, totalTimeout, false);
    }

    public JsonElement await(TransportResponse submit, Consumer<UploadProgress> onProgress, Duration budget) {
        return await(submit, onProgress, budget, true);
    }

    private JsonElement await(TransportResponse submit, Consumer<UploadProgress> onProgress,
                              Duration budget, boolean bounded) {
        TaskEnvelope envelope = TaskEnvelope.parse(submit.body());

        boolean sendsProgress = submit.body() != null
                && submit.body().isJsonObject()
                && submit.body().getAsJsonObject().has("progress");
        Consumer<UploadProgress> progressSink = sendsProgress ? onProgress : null;
        int cursor = report(envelope, 0, progressSink);

        if (envelope.terminal()) {
            return unwrap(envelope);
        }

        String requestId = envelope.requestId();
        long deadline = System.nanoTime() + budget.toNanos();
        int transportFailures = 0;
        int notFound = 0;
        String pollRequestId = randomId();
        try {
            while (true) {
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0) {
                    throw new TaskWaitTimeoutException(requestId, budget.toMillis());
                }
                if (Thread.currentThread().isInterrupted()) {
                    throw new ThreadInterrupt(new InterruptedException());
                }
                Map<String, Object> body = new LinkedHashMap<>();
                body.put("request_id", requestId);
                if (progressSink != null) {
                    body.put("after_progress", cursor);
                }
                try {
                    Duration pollTimeout = Duration.ofNanos(Math.min(retrieveTimeout.toNanos(), remaining));
                    TransportResponse response = transport.post(
                            routePrefix + "/retrieve_future", body, Map.of("x-request-id", pollRequestId),
                            pollTimeout);
                    envelope = TaskEnvelope.parse(response.body());
                    transportFailures = 0;
                    notFound = 0;
                } catch (TwinkleServiceException error) {
                    if (bounded) {
                        throw error;
                    }
                    int status = error.statusCode();
                    if (status == 404) {
                        notFound++;
                        if (notFound > NOT_FOUND_RETRY_MAX) {
                            throw new TaskRecordLostException(requestId);
                        }
                        continue;
                    }
                    if (status == 408 || status >= 500) {
                        transportFailures++;
                        if (transportFailures > TRANSPORT_RETRY_MAX) {
                            throw error;
                        }
                        sleep(requestId, transportFailures);
                        continue;
                    }
                    throw error;
                } catch (TwinkleTransportException error) {
                    if (bounded) {
                        throw error;
                    }
                    transportFailures++;
                    if (transportFailures > TRANSPORT_RETRY_MAX) {
                        throw error;
                    }
                    sleep(requestId, transportFailures);
                    continue;
                }

                cursor = report(envelope, cursor, progressSink);
                if (envelope.terminal()) {
                    return unwrap(envelope);
                }
                pollRequestId = randomId();
            }
        } catch (ThreadInterrupt interrupt) {
            cancelThenRestore(requestId);
            throw new TwinkleTransportException("Interrupted while waiting for task " + requestId,
                interrupt.getCause());
        } catch (RuntimeException error) {
            if (Thread.currentThread().isInterrupted()) {
                cancelThenRestore(requestId);
            }
            throw error;
        }
    }

    /** Best-effort cancel of a task that has not started. Never masks the original failure. */
    public void cancel(String requestId) {
        cancelQuietly(requestId);
    }

    private static JsonElement unwrap(TaskEnvelope envelope) {
        switch (envelope.status()) {
            case COMPLETED:
                return envelope.result();
            case FAILED:
                ErrorPayload failure = envelope.error();
                if (failure == null) {
                    throw new TwinkleProtocolException(
                            "Task " + envelope.requestId() + " failed without an error payload");
                }
                throw new TaskFailedException(failure.error(), failure.category(), failure.errorCode(),
                        envelope.requestId(), failure.details(), failure.traceback());
            case CANCELLED:
                ErrorPayload cancelled = envelope.error();
                throw new TaskCancelledException(
                        cancelled == null ? "Task cancelled" : cancelled.error(),
                        envelope.requestId(),
                        cancelled == null ? null : cancelled.errorCode());
            default:
                throw new TwinkleProtocolException(
                        "Task " + envelope.requestId() + " is not terminal: " + envelope.status());
        }
    }

    private static int report(TaskEnvelope envelope, int cursor, Consumer<UploadProgress> onProgress) {
        UploadProgress progress = envelope.progress();
        if (onProgress != null && progress != null && progress.sequence() > cursor) {
            onProgress.accept(progress);
            return progress.sequence();
        }
        return cursor;
    }

    private void sleep(String requestId, int failures) {
        long millis = Math.min(30_000L, (long) Math.pow(2, failures) * 1000L);
        try {
            Thread.sleep(millis);
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new ThreadInterrupt(error);
        }
    }

    private void cancelQuietly(String requestId) {
        try {
            transport.post(routePrefix + "/cancel", Map.of("request_id", requestId), Map.of(),
                    Duration.ofSeconds(2));
        } catch (RuntimeException ignored) {
            // Best effort: a failed cancel must not mask the interrupt.
        }
    }
    /**
     * Clears the interrupt flag for the duration of the cancel POST, then restores it.
     * OkHttp/Okio fails the request immediately when the calling thread is interrupted.
     */
    private void cancelThenRestore(String requestId) {
        boolean interrupted = Thread.interrupted();
        try {
            cancelQuietly(requestId);
        } finally {
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }
    private static String randomId() {
        return UUID.randomUUID().toString().replace("-", "");
    }

    /** Internal signal so the outer handler can cancel before re-raising. */
    private static final class ThreadInterrupt extends RuntimeException {
        ThreadInterrupt(Throwable cause) {
            super(cause);
        }
    }
}
