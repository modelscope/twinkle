package io.github.modelscope.twinkle.transport;

import java.time.Duration;
import java.util.Map;

/**
 * Minimal HTTP abstraction used by every resource client.
 *
 * <p>Compared with the 4.0 interface it can carry per-request headers, a
 * per-request timeout and the response headers. Those are required by the 5.0
 * protocol: task polling overrides {@code x-request-id}, sampler
 * {@code create} reports idempotency support through a response header, and
 * checkpoint deletion takes a {@code missing_ok} query flag.
 */
public interface HttpTransport extends AutoCloseable {

    TransportResponse get(String path, Map<String, ?> query);

    TransportResponse get(String path, Map<String, ?> query, Duration timeout);

    TransportResponse post(String path, Object payload);

    TransportResponse post(String path, Object payload, Map<String, String> headers);

    TransportResponse post(String path, Object payload, Map<String, String> headers, Duration timeout);

    TransportResponse postJson(String path, String json, Map<String, String> headers, Duration timeout);

    TransportResponse delete(String path, Map<String, ?> query);

    void setSessionId(String sessionId);

    String sessionId();

    @Override
    void close();
}
