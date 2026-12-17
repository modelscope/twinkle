package io.github.modelscope.twinkle.internal;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.types.CapacityInfo;
import io.github.modelscope.twinkle.types.CheckpointPath;
import io.github.modelscope.twinkle.types.ClientFeatures;
import io.github.modelscope.twinkle.types.DeleteCheckpointResult;
import io.github.modelscope.twinkle.types.ProtocolLimits;
import io.github.modelscope.twinkle.types.ServerCapabilities;
import io.github.modelscope.twinkle.types.SupportedModel;
import io.github.modelscope.twinkle.types.WeightsInfo;

import java.util.ArrayList;
import java.util.List;

/** Maps server JSON onto public records, preserving unknown fields. */
public final class ResponseMapper {

    private ResponseMapper() {}

    public static CapacityInfo capacityInfo(JsonObject source) {
        JsonObject copy = source.deepCopy();
        return new CapacityInfo(
                requiredInt(copy, "max_loras"),
                requiredInt(copy, "used_loras"),
                requiredInt(copy, "free_loras"),
                copy);
    }

    public static ServerCapabilities serverCapabilities(JsonObject source) {
        JsonObject copy = source.deepCopy();
        JsonArray values = required(copy, "supported_models").getAsJsonArray();
        List<SupportedModel> models = new ArrayList<>();
        for (JsonElement value : values) {
            JsonObject model = value.getAsJsonObject();
            models.add(new SupportedModel(
                    requiredString(model, "model_name"),
                    optionalString(model, "base_model"),
                    optionalString(model, "training_backend"),
                    model));
        }
        int protocolVersion = copy.has("protocol_version") && !copy.get("protocol_version").isJsonNull()
                ? copy.get("protocol_version").getAsInt() : 1;
        ClientFeatures features = parseFeatures(copy);
        ProtocolLimits limits = parseLimits(copy);
        return new ServerCapabilities(List.copyOf(models), protocolVersion, features, limits, copy);
    }

    public static CheckpointPath checkpointPath(JsonObject source, String runId, String checkpointId) {
        JsonObject copy = source.deepCopy();
        String type = checkpointId.contains("/")
                ? checkpointId.substring(0, checkpointId.indexOf('/')) : "";
        return new CheckpointPath(
                requiredString(copy, "path"),
                requiredString(copy, "twinkle_path"),
                runId,type,checkpointId,copy);
    }

    public static DeleteCheckpointResult deleteCheckpoint(JsonObject source) {
        JsonObject copy = source.deepCopy();
        boolean success = copy.has("success") && copy.remove("success").getAsBoolean();
        String message = copy.has("message") ? copy.remove("message").getAsString() : "";
        return new DeleteCheckpointResult(success, message, copy);
    }

    public static WeightsInfo weightsInfo(JsonObject source) {
        JsonObject copy = source.deepCopy();
        Integer rank = copy.has("lora_rank") && !copy.get("lora_rank").isJsonNull()
                ? copy.remove("lora_rank").getAsInt() : null;
        boolean lora = copy.has("is_lora") && copy.remove("is_lora").getAsBoolean();
        return new WeightsInfo(
                requiredString(copy, "training_run_id"),
                requiredString(copy, "base_model"),
                requiredString(copy, "model_owner"),
                lora,rank,copy);
    }

    private static ClientFeatures parseFeatures(JsonObject source) {
        JsonElement value = source.get("features");
        if (value == null || !value.isJsonObject()) {
            return ClientFeatures.defaults();
        }
        JsonObject features = value.getAsJsonObject();
        return new ClientFeatures(
                bool(features, "task_envelope", true),
                bool(features, "cancel", false),
                bool(features, "data_plane", false),
                bool(features, "full_training", false),
                bool(features, "batch_retrieve", false));
    }

    private static ProtocolLimits parseLimits(JsonObject source) {
        JsonElement value = source.get("limits");
        if (value == null || !value.isJsonObject()) {
            return ProtocolLimits.empty();
        }
        JsonObject limits = value.getAsJsonObject();
        Double longPoll = limits.has("long_poll_timeout_seconds") && !limits.get("long_poll_timeout_seconds").isJsonNull()
                ? limits.get("long_poll_timeout_seconds").getAsDouble() : null;
        Long payload = limits.has("max_payload_bytes") && !limits.get("max_payload_bytes").isJsonNull()
                ? limits.get("max_payload_bytes").getAsLong() : null;
        Long batch = limits.has("max_batch_size") && !limits.get("max_batch_size").isJsonNull()
                ? limits.get("max_batch_size").getAsLong() : null;
        return new ProtocolLimits(longPoll, payload, batch);
    }

    private static boolean bool(JsonObject value, String name, boolean fallback) {
        return value.has(name) && !value.get(name).isJsonNull() ? value.get(name).getAsBoolean() : fallback;
    }

    private static String optionalString(JsonObject value, String name) {
        return value.has(name) && !value.get(name).isJsonNull() ? value.get(name).getAsString() : null;
    }

    private static int requiredInt(JsonObject value, String name) {
        return required(value, name).getAsInt();
    }

    private static String requiredString(JsonObject value, String name) {
        return required(value, name).getAsString();
    }

    private static JsonElement required(JsonObject value, String name) {
        JsonElement result = value.remove(name);
        if (result == null || result.isJsonNull()) {
            throw new TwinkleProtocolException("Server response is missing required field: " + name);
        }
        return result;
    }
}
