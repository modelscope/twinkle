package io.github.modelscope.twinkle.config;

import java.time.Duration;
import java.util.Objects;
import java.util.function.Supplier;

/**
 * Holds immutable client configuration.
 *
 * <p>The base URL is normalised to end with {@code /api/v1}, matching the 5.0
 * server mount point. Timeouts are split because a task poll is a long-poll
 * (30s window by default) while an ordinary request returns immediately.
 *
 * @param apiBaseUrl        normalised server API base URL
 * @param routePrefix       management API route prefix (default {@code /twinkle})
 * @param apiKeySupplier    supplier for the authentication token
 * @param connectTimeout    TCP connect timeout
 * @param requestTimeout    timeout for ordinary requests
 * @param retrieveTimeout   timeout for one {@code retrieve_future} long-poll
 * @param heartbeatInterval session heartbeat interval
 */
public record ClientConfig(
        String apiBaseUrl,
        String routePrefix,
        Supplier<String> apiKeySupplier,
        Duration connectTimeout,
        Duration requestTimeout,
        Duration retrieveTimeout,
        Duration heartbeatInterval) {

    public static final String DEFAULT_BASE_URL = "http://127.0.0.1:8000";
    public static final String DEFAULT_TOKEN = "EMPTY_TOKEN";
    public static final String DEFAULT_ROUTE_PREFIX = "/twinkle";

    public static Builder builder() {
        return new Builder();
    }

    /** Collects client options and validates them before construction. */
    public static final class Builder {

        private String baseUrl;
        private String routePrefix = DEFAULT_ROUTE_PREFIX;
        private Supplier<String> apiKeySupplier;
        private Duration connectTimeout = Duration.ofSeconds(30);
        private Duration requestTimeout = Duration.ofSeconds(90);
        private Duration retrieveTimeout = Duration.ofSeconds(90);
        private Duration heartbeatInterval = Duration.ofSeconds(10);

        public Builder baseUrl(String value) {
            this.baseUrl = value;
            return this;
        }

        public Builder routePrefix(String value) {
            this.routePrefix = value;
            return this;
        }

        public Builder apiKey(String value) {
            this.apiKeySupplier = () -> value;
            return this;
        }

        public Builder apiKeySupplier(Supplier<String> value) {
            this.apiKeySupplier = value;
            return this;
        }

        public Builder connectTimeout(Duration value) {
            this.connectTimeout = value;
            return this;
        }

        public Builder requestTimeout(Duration value) {
            this.requestTimeout = value;
            return this;
        }

        public Builder retrieveTimeout(Duration value) {
            this.retrieveTimeout = value;
            return this;
        }

        public Builder heartbeatInterval(Duration value) {
            this.heartbeatInterval = value;
            return this;
        }

        public ClientConfig build() {
            String server = normalizeBaseUrl(
                    baseUrl == null || baseUrl.isBlank() ? DEFAULT_BASE_URL : baseUrl);
            String prefix = normalizePrefix(routePrefix);
            Supplier<String> supplier = apiKeySupplier == null ? () -> DEFAULT_TOKEN : apiKeySupplier;
            validateDuration(connectTimeout, "connectTimeout");
            validateDuration(requestTimeout, "requestTimeout");
            validateDuration(retrieveTimeout, "retrieveTimeout");
            validateDuration(heartbeatInterval, "heartbeatInterval");
            String token = Objects.requireNonNull(supplier.get(), "apiKey must not be null").trim();
            if (token.isEmpty()) {
                throw new IllegalArgumentException("apiKey must not be blank");
            }
            return new ClientConfig(server, prefix, supplier, connectTimeout, requestTimeout,
                    retrieveTimeout, heartbeatInterval);
        }

        private static String normalizeBaseUrl(String value) {
            String result = value == null || value.isBlank() ? DEFAULT_BASE_URL : value.trim();
            result = result.replaceAll("/+$", "");
            return result.endsWith("/api/v1") ? result : result + "/api/v1";
        }

        private static String normalizePrefix(String value) {
            if (value == null || value.isBlank()) {
                return "";
            }
            String result = value.trim().replaceAll("/+$", "");
            if (!result.startsWith("/")) {
                throw new IllegalArgumentException("routePrefix must start with '/'");
            }
            return result;
        }

        private static void validateDuration(Duration value, String name) {
            if (value == null || value.isZero() || value.isNegative()) {
                throw new IllegalArgumentException(name + " must be greater than zero");
            }
        }
    }
}
