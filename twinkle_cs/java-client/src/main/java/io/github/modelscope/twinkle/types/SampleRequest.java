package io.github.modelscope.twinkle.types;

import com.google.gson.JsonElement;

import java.util.List;
import java.util.Map;

/**
 * Sampling request.
 *
 * <p>5.0 has no top-level {@code num_samples}: it is a sampling parameter and
 * must travel inside {@code sampling_params}. The record keeps the convenience
 * field so callers do not have to copy it in by hand.
 *
 * @param inputs                  Trajectory or InputFeature entries
 * @param samplingParams          sampling parameters (max_tokens, temperature, ...)
 * @param adapterName             deployed adapter name, may be empty
 * @param adapterUri              explicit adapter URI (twinkle:// or local path)
 * @param numSamples              completions per prompt; merged into samplingParams
 * @param tokenOnly               return tokens/logprobs only, no new_input_feature
 * @param requireDeployedAdapter  reject requests for an undeployed adapter
 * @param clientSampleId          stable id used by the server for deduplication
 * @param idempotencyKey          value for the {@code Idempotency-Key} header
 */
public record SampleRequest(
        List<JsonElement> inputs,
        Map<String, ?> samplingParams,
        String adapterName,
        String adapterUri,
        int numSamples,
        boolean tokenOnly,
        Boolean requireDeployedAdapter,
        String clientSampleId,
        String idempotencyKey) {

    public SampleRequest {
        if (inputs == null || inputs.isEmpty()) {
            throw new IllegalArgumentException("inputs must not be empty");
        }
        inputs = List.copyOf(inputs);
        if (numSamples <= 0) {
            throw new IllegalArgumentException("numSamples must be greater than 0");
        }
        adapterName = adapterName == null ? "" : adapterName;
    }

    /** Convenience constructor for the common case. */
    public SampleRequest(List<JsonElement> inputs, Map<String, ?> samplingParams, String adapterName,
                         String adapterUri, int numSamples) {
        this(inputs, samplingParams, adapterName, adapterUri, numSamples, false, null, null, null);
    }

    public SampleRequest withTokenOnly(boolean value) {
        return new SampleRequest(inputs, samplingParams, adapterName, adapterUri, numSamples, value,
                requireDeployedAdapter, clientSampleId, idempotencyKey);
    }

    public SampleRequest withClientSampleId(String value) {
        return new SampleRequest(inputs, samplingParams, adapterName, adapterUri, numSamples, tokenOnly,
                requireDeployedAdapter, value, idempotencyKey);
    }

    public SampleRequest withIdempotencyKey(String value) {
        return new SampleRequest(inputs, samplingParams, adapterName, adapterUri, numSamples, tokenOnly,
                requireDeployedAdapter, clientSampleId, value);
    }
}
