package io.github.modelscope.twinkle.types;

import com.google.gson.JsonObject;

import java.util.List;

/**
 * One input's sampling result.
 *
 * @param sequences       sampled sequences
 * @param promptTokenIds  prompt token ids, when the backend echoes them
 * @param raw             response as received, unknown fields preserved
 */
public record SampleResult(
        List<SampledSequence> sequences,
        List<Integer> promptTokenIds,
        JsonObject raw) {

    public SampleResult {
        sequences = sequences == null ? List.of() : List.copyOf(sequences);
        promptTokenIds = promptTokenIds == null ? null : List.copyOf(promptTokenIds);
        raw = raw == null ? new JsonObject() : raw;
    }

    /** Compatibility constructor for callers that only use sequences. */
    public SampleResult(List<SampledSequence> sequences) {
        this(sequences, null, new JsonObject());
    }
}
