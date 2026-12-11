package io.github.modelscope.twinkle.types;

import com.google.gson.JsonObject;

/**
 * Describes a base model supported by the server.
 *
 * @param modelName       the supported model name
 * @param baseModel       non-null for adapter entries; requests route to this base model
 * @param trainingBackend configured training backend, if known
 * @param extensions      additional server-defined model fields
 */
public record SupportedModel(
        String modelName,
        String baseModel,
        String trainingBackend,
        JsonObject extensions) {

    /** Compatibility constructor for callers that do not distinguish adapter entries. */
    public SupportedModel(String modelName, JsonObject extensions) {
        this(modelName, null, null, extensions);
    }
}
