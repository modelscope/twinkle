package io.github.modelscope.twinkle.model;

import io.github.modelscope.twinkle.exception.TwinkleServiceException;
import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.transport.TransportResponse;

import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Client-wide registry of server-side trainings.
 *
 * <p>Mirrors {@code twinkle_client._training_releases}: it lets
 * {@link io.github.modelscope.twinkle.TwinkleClient#close()} release every adapter even
 * when the caller never closed the {@link ModelClient}, and it makes an add that loses a
 * client-close race fail loudly instead of leaking a LoRA slot.
 */
public final class TrainingReleases {

    private static final Logger LOG = Logger.getLogger(TrainingReleases.class.getName());

    /** Upper bound for one submit inside {@link #close}; Python uses min(1s, remaining). */
    private static final Duration MAX_SUBMIT = Duration.ofSeconds(1);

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

    /** Strict removal used by {@code ModelClient.removeAdapter}: submit, await, forget. */
    void release(Release release, HttpTransport transport, TaskFuture future, boolean missingOk) {
        TransportResponse response = submit(release, transport, null, missingOk);
        if (response == null) {
            return;
        }
        future.await(response);
        release.forget().run();
    }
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

        Map<Release, TransportResponse> submitted = new LinkedHashMap<>();
        for (Release release : pending) {
            long remaining = deadline - System.nanoTime();
            if (remaining <= 0) {
                break;
            }
            try {
                TransportResponse response = submit(release, transport,
                    min(Duration.ofNanos(remaining), MAX_SUBMIT), true);
                if (response != null) {
                    submitted.put(release, response);
                }
            } catch (RuntimeException error) {
                LOG.log(Level.WARNING,
                    "Could not submit release for training " + release.trainingId(), error);
            }
        }

        List<String> unconfirmed = new ArrayList<>();
        for (Map.Entry<Release, TransportResponse> entry : submitted.entrySet()) {
            long remaining = deadline - System.nanoTime();
            if (remaining <= 0) {
                unconfirmed.add(entry.getKey().trainingId());
                continue;
            }
            try {
                future.await(entry.getValue(), null, Duration.ofNanos(remaining));
                entry.getKey().forget().run();
            } catch (RuntimeException error) {
                unconfirmed.add(entry.getKey().trainingId());
                LOG.log(Level.WARNING,
                    "Could not confirm release for training " + entry.getKey().trainingId(), error);
            }
        }
        if (!unconfirmed.isEmpty()) {
            LOG.warning("Training resource release unconfirmed for " + String.join(", ", unconfirmed));
        }
        synchronized (this) {
            releases.clear();
        }
    }

    private TransportResponse submit(Release release, HttpTransport transport,
                                     Duration timeout, boolean missingOk) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("training_id", release.trainingId());
        body.put("adapter_name", release.adapterName());
        try {
            return timeout == null
                ? transport.post(release.url(), body)
                : transport.post(release.url(), body, Map.of(), timeout);
        } catch (TwinkleServiceException error) {
            if (error.statusCode() == 404 && Integer.valueOf(404).equals(error.errorCode())) {
                release.forget().run();
                if (missingOk) {
                    return null;
                }
            }
            throw error;
        }
    }

    private static Duration min(Duration left, Duration right) {
        return left.compareTo(right) <= 0 ? left : right;
    }
}
