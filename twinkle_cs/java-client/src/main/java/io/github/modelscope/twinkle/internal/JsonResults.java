package io.github.modelscope.twinkle.internal;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;

/**
 * Helpers for the two-layer result shape of 5.0 model responses.
 *
 * <p>A task envelope's {@code result} is the endpoint's response model; most
 * model endpoints wrap their value again in {@code {"result": ...}}, while
 * {@code save} returns its fields directly. {@link #inner(JsonElement)} accepts
 * both shapes.
 */
public final class JsonResults {

    private JsonResults() {
    }

    public static JsonElement inner(JsonElement result) {
        if (result == null || result.isJsonNull()) {
            return null;
        }
        if (result.isJsonObject()) {
            JsonObject object = result.getAsJsonObject();
            if (object.has("result") && !object.get("result").isJsonNull()) {
                return object.get("result");
            }
        }
        return result;
    }

    public static JsonObject object(JsonElement value, String what) {
        if (value == null || !value.isJsonObject()) {
            throw new TwinkleProtocolException("Expected a JSON object for " + what);
        }
        return value.getAsJsonObject();
    }

    public static String string(JsonObject value, String name) {
        return value.has(name) && !value.get(name).isJsonNull() ? value.get(name).getAsString() : null;
    }

    public static String requiredString(JsonObject value, String name) {
        String result = string(value, name);
        if (result == null) {
            throw new TwinkleProtocolException("Server response is missing required field: " + name);
        }
        return result;
    }
}
