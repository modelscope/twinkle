package io.github.modelscope.twinkle.task;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

/**
 * Latest upload snapshot carried by a task envelope.
 *
 * <p>{@code uploadedBytes} may be lower than {@code committedBytes} after
 * server-side deduplication.
 */
public record UploadProgress(int sequence, String stage, long uploadedBytes, Long totalBytes,
                             long committedBytes) {

    public static UploadProgress from(JsonElement element) {
        if (element == null || !element.isJsonObject()) {
            return null;
        }
        JsonObject value = element.getAsJsonObject();
        return new UploadProgress(
                value.has("sequence") ? value.get("sequence").getAsInt() : 0,
                value.has("stage") && !value.get("stage").isJsonNull() ? value.get("stage").getAsString() : "preparing",
                value.has("uploaded_bytes") ? value.get("uploaded_bytes").getAsLong() : 0L,
                value.has("total_bytes") && !value.get("total_bytes").isJsonNull()
                        ? value.get("total_bytes").getAsLong()
                        : null,
                value.has("committed_bytes") ? value.get("committed_bytes").getAsLong() : 0L);
    }
}
