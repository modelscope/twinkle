package io.github.modelscope.twinkle.transport;

import java.time.Duration;
import java.util.Set;

/**
 * Retry policy for idempotent requests.
 *
 * <p>The 5.0 client retries only {@code GET} and {@code DELETE}; a {@code POST}
 * may not be replayed unless it carries an explicit idempotency key, because
 * control-plane calls such as {@code create_session} have no dedup key.
 *
 * @param maxAttempts        total attempts including the first one
 * @param initialBackoff     delay before the second attempt
 * @param multiplier         backoff multiplier
 * @param retryableStatuses  HTTP status codes worth retrying
 */
public record RetryPolicy(int maxAttempts, Duration initialBackoff, double multiplier,
                          Set<Integer> retryableStatuses) {

    public RetryPolicy {
        if (maxAttempts < 1) {
            throw new IllegalArgumentException("maxAttempts must be at least 1");
        }
        if (initialBackoff == null || initialBackoff.isNegative()) {
            throw new IllegalArgumentException("initialBackoff must not be negative");
        }
        if (multiplier < 1.0) {
            throw new IllegalArgumentException("multiplier must be at least 1.0");
        }
        retryableStatuses = Set.copyOf(retryableStatuses);
    }

    /** The defaults used by the 5.0 Python client: 4 attempts on 408/429/5xx. */
    public static RetryPolicy defaults() {
        return new RetryPolicy(4, Duration.ofMillis(250), 2.0, Set.of(408, 429, 500, 502, 503, 504));
    }

    public boolean retryableStatus(int status) {
        return retryableStatuses.contains(status);
    }

    /** Delay before attempt {@code attempt} (2 for the first retry). */
    public Duration backoff(int attempt) {
        double factor = Math.pow(multiplier, Math.max(0, attempt - 2));
        return Duration.ofMillis((long) (initialBackoff.toMillis() * factor));
    }
}
