package io.github.modelscope.twinkle.transport;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonPrimitive;

import java.util.Collection;
import java.util.Map;

/**
 * Recursively encodes Twinkle request payloads.
 *
 * <p>Null map values are dropped rather than serialized as JSON {@code null}.
 * The 5.0 server distinguishes an absent optional field from an explicit null
 * (the Python client serializes with {@code exclude_none=True}), so sending
 * nulls would turn "not requested" into "explicitly null" and can fail a
 * strict request model.
 *
 * <p>{@link TwinkleSerializable} values stay encoded as JSON <em>strings</em>:
 * {@code DatasetMeta} and the model-side {@code LoraConfig} are expected on the
 * wire in that form. The sampler's adapter config is different; callers pass a
 * raw {@link JsonValue} object there.
 */
public final class TwinkleJsonCodec {

    private final Gson gson = new GsonBuilder().create();

    public Gson gson() {
        return gson;
    }

    public JsonElement encode(Object value) {
        if (value == null) {
            return JsonNull.INSTANCE;
        }
        if (value instanceof JsonValue raw) {
            return raw.value();
        }
        if (value instanceof JsonElement json) {
            return json;
        }
        if (value instanceof TwinkleSerializable serializable) {
            return new JsonPrimitive(gson.toJson(serializable.toTwinkleJson()));
        }
        if (value instanceof Map<?, ?> map) {
            JsonObject object = new JsonObject();
            map.forEach((key, item) -> {
                if (item != null) {
                    object.add(String.valueOf(key), encode(item));
                }
            });
            return object;
        }
        if (value instanceof Collection<?> collection) {
            JsonArray array = new JsonArray();
            for (Object item : collection) {
                array.add(encode(item));
            }
            return array;
        }
        if (value.getClass().isArray()) {
            return gson.toJsonTree(value);
        }
        return gson.toJsonTree(value);
    }
}
