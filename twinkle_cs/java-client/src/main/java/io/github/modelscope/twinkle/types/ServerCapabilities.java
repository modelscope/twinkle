package io.github.modelscope.twinkle.types;

import com.google.gson.JsonObject;

import java.util.List;

/**
 * Describes the capabilities advertised by the server.
 *
 * @param supportedModels the base models currently supported by the server
 * @param extensions additional server-defined fields
 */
public record ServerCapabilities(
        List<SupportedModel> supportedModels,
        int protocolVersion,
        ClientFeatures features,
        ProtocolLimits limits,
        JsonObject extensions) {

    public ServerCapabilities {
        supportedModels = supportedModels == null ? List.of() : List.copyOf(supportedModels);
        features = features == null ? ClientFeatures.defaults() : features;
        limits = limits == null ? ProtocolLimits.empty() : limits;
    }

    /** Compatibility constructor for callers written against the 4.0 shape. */
    public ServerCapabilities(List<SupportedModel> supportedModels, JsonObject extensions) {
        this(supportedModels, 1, ClientFeatures.defaults(), ProtocolLimits.empty(), extensions);
    }
}
