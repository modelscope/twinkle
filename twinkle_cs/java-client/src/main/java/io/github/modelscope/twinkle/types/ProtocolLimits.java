package io.github.modelscope.twinkle.types;

/**
 * Protocol limits advertised by the server.
 *
 * @param longPollTimeoutSeconds how long {@code retrieve_future} may block
 * @param maxPayloadBytes        maximum request body size, when enforced
 * @param maxBatchSize           maximum inputs per request, when enforced
 */
public record ProtocolLimits(
        Double longPollTimeoutSeconds,
        Long maxPayloadBytes,
        Long maxBatchSize) {

    public static ProtocolLimits empty() {
        return new ProtocolLimits(null, null, null);
    }
}
