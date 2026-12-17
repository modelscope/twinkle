package io.github.modelscope.twinkle.task;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

/**
 * The single representation of a failure on the wire.
 *
 * <p>{@code errorCode} is the server's domain code, deliberately separate from
 * the HTTP status: an execution-time failure is delivered over HTTP 200.
 *
 * @param error      human readable message
 * @param category   {@code unknown}, {@code user} or {@code server}
 * @param errorCode  server domain code in the 400-599 range
 * @param requestId  server-side request id
 * @param traceback  server traceback, only for {@code category=server}
 * @param details    per-field validation details
 */
public record ErrorPayload(String error, String category, Integer errorCode, String requestId,
                           String traceback, JsonArray details) {

    public ErrorPayload {
        details = details == null ? new JsonArray() : details.deepCopy();
    }

    public static ErrorPayload from(JsonElement element) {
        if (element == null || !element.isJsonObject()) {
            return null;
        }
        JsonObject value = element.getAsJsonObject();
        return new ErrorPayload(
                string(value, "error", "Unknown task failure"),
                string(value, "category", "unknown"),
                integer(value, "error_code"),
                string(value, "request_id", null),
                string(value, "traceback", null),
                value.has("details") && value.get("details").isJsonArray()
                        ? value.getAsJsonArray("details").deepCopy()
                        : new JsonArray());
    }

    private static String string(JsonObject value, String name, String fallback) {
        return value.has(name) && !value.get(name).isJsonNull() ? value.get(name).getAsString() : fallback;
    }

    private static Integer integer(JsonObject value, String name) {
        return value.has(name) && !value.get(name).isJsonNull() ? value.get(name).getAsInt() : null;
    }
}
