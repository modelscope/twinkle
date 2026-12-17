package io.github.modelscope.twinkle.transport;

import com.google.gson.JsonElement;

import java.util.Locale;
import java.util.Map;

/**
 * One HTTP reply: parsed JSON body, status code and response headers.
 *
 * <p>Header names are stored in lower case; use {@link #header(String)} for a
 * case-insensitive lookup. The 5.0 protocol needs response headers to detect
 * sampler idempotency support, so a body-only return type is not enough.
 *
 * @param body    parsed JSON body; an empty object for empty responses
 * @param status  HTTP status code
 * @param headers response headers, keyed by lower-case name
 */
public record TransportResponse(JsonElement body, int status, Map<String, String> headers) {

    public TransportResponse {
        headers = Map.copyOf(headers);
    }

    /** Returns a header value, or {@code null} when the server did not send it. */
    public String header(String name) {
        if (name == null) {
            return null;
        }
        return headers.get(name.toLowerCase(Locale.ROOT));
    }
}
