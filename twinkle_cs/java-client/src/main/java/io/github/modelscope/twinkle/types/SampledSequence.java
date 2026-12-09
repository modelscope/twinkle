package io.github.modelscope.twinkle.types;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

import java.util.List;

/**
 * One sampled sequence.
 *
 * @param stopReason       {@code length} / {@code stop} / {@code abort} / {@code error}
 * @param tokens           sampled token ids
 * @param logprobs         per-token log-probabilities, as received
 * @param decoded          decoded text
 * @param text             assistant content parsed by the serving template
 * @param newInputFeature  complete trajectory after sampling
 * @param routedExperts    expert routing exported by token-only sampling
 * @param samplingMasks    support sets for sampled tokens
 * @param raw              sequence as received, unknown fields preserved
 */
public record SampledSequence(
        String stopReason,
        List<Integer> tokens,
        JsonElement logprobs,
        String decoded,
        String text,
        JsonObject newInputFeature,
        JsonElement routedExperts,
        JsonElement samplingMasks,
        JsonObject raw) {

    public SampledSequence {
        tokens = tokens == null ? List.of() : List.copyOf(tokens);
        raw = raw == null ? new JsonObject() : raw;
    }

    /** Compatibility constructor for callers that only need the common fields. */
    public SampledSequence(String stopReason, List<Integer> tokens, String decoded, JsonElement raw) {
        this(stopReason, tokens, null, decoded, null, null, null, null,
                raw != null && raw.isJsonObject() ? raw.getAsJsonObject() : new JsonObject());
    }
}
