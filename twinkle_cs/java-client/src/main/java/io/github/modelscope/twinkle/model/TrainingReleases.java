package io.github.modelscope.twinkle.model;

import io.github.modelscope.twinkle.exception.TwinkleServiceException;
import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Client-wide registry of server-side trainings.
 *
 * <p>Mirrors {@code twinkle_client._training_releases}: it lets
 * {@link io.github.modelscope.twinkle.TwinkleClient#close()} release every adapter even
 * when the caller never closed the {@link ModelClient}, and it makes an add that loses a
 * client-close race fail loudly instead of leaking a LoRA slot.
 */
public final class TrainingReleases {

    /** One server-side training and how to forget its local binding. */
    public record Release(String url, String adapterName, String trainingId, Runnable forget) {}

    private final Map<String, Release> releases = new ConcurrentHashMap<>();
    private boolean closing;

    synchronized void add(Release release) {
        if (closing) {
            throw new IllegalStateException(
                "Client closed while creating a training; the server lease will expire.");
        }
        releases.put(release.trainingId(), release);
    }

    synchronized void discard(String trainingId) {
        releases.remove(trainingId);
    }

    /**
     * Submits one {@code remove_adapter} and waits for its task.
     *
     * <p>A 404 whose {@code error_code} is also 404 means the server already dropped the
     * training: treat it as released ({@code missingOk}) or rethrow (strict removal).
     */
    void release(Release release, HttpTransport transport, TaskFuture future, boolean missingOk) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("training_id", release.trainingId());
        body.put("adapter_name", release.adapterName());
        try {
            future.await(transport.post(release.url(), body));
        } catch (TwinkleServiceException error) {
            if (error.statusCode() == 404 && Integer.valueOf(404).equals(error.errorCode())) {
                release.forget().run();
                if (missingOk) {
                    return;
                }
            }
            throw error;
        }
        release.forget().run();
    }
   /** Best-effort release of everything still registered, bounded by {@code budget}. */
    void close(HttpTransport transport, TaskFuture future, Duration budget) {
        List<Release> pending;
        synchronized (this) {
            if (closing) {
                return;
            }
            closing = true;
            pending = List.copyOf(releases.values());
        }
        long deadline = System.nanoTime() + budget.toNanos();
        for (Release release : pending) {
            if (System.nanoTime() >= deadline) {
                break;
            }
            try {
                release(release, transport, future, true);
            } catch (RuntimeException ignored) {
                // Best effort: the server lease expires an unconfirmed training anyway.
            }
        }
        synchronized (this) {
            releases.clear();
        }
    }
}