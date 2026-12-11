package io.github.modelscope.twinkle.sampler;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.exception.TwinkleValidationException;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.transport.JsonValue;
import io.github.modelscope.twinkle.transport.TransportResponse;
import io.github.modelscope.twinkle.types.LoraConfig;
import io.github.modelscope.twinkle.types.SampleRequest;
import io.github.modelscope.twinkle.types.SampleResult;
import io.github.modelscope.twinkle.types.SampledSequence;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Synchronous operations for one remote sampler.
 *
 * <p>{@code sample} is a 5.0 task endpoint: the body has no top-level
 * {@code num_samples} and the reply is a task envelope. The sampler advertises
 * idempotency support through {@code X-Twinkle-Sample-Idempotency} on the
 * {@code create} reply; when present, retries can carry {@code Idempotency-Key}.
 */
public final class SamplerClient implements AutoCloseable {

    private static final List<String> MEDIA_KEYS = List.of("images", "videos", "audios", "user_data");

    private final HttpTransport transport;
    private final TaskFuture future;
    private final String modelId;
    private final String basePath;
    private final boolean idempotencySupported;

    private volatile String adapterName;

    SamplerClient(HttpTransport transport, TaskFuture future, String modelId) {
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalArgumentException("modelId must not be blank");
        }
        this.transport = transport;
        this.future = future;
        this.modelId = stripScheme(modelId);
        this.basePath = "/sampler/" + encodeSegment(this.modelId) + "/twinkle";
        TransportResponse response = transport.post(basePath + "/create", Map.of());
        this.idempotencySupported = "1".equals(response.header("X-Twinkle-Sample-Idempotency"));
    }

    public String modelId() {
        return modelId;
    }

    public String adapterName() {
        return adapterName;
    }

    /** Whether the sampler accepts the {@code Idempotency-Key} header. */
    public boolean idempotencySupported() {
        return idempotencySupported;
    }

    public SamplerClient useAdapter(String value) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("adapterName must not be blank");
        }
        adapterName = value;
        return this;
    }

    /** Adds a LoRA adapter to the sampler programmatically. */
    public JsonObject addAdapter(String name, LoraConfig config) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("adapterName must not be blank");
        }
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("adapter_name", name);
        body.put("config", new JsonValue(config.toPeftConfig()));
        JsonElement response = transport.post(basePath + "/add_adapter_to_sampler", body).body();
        adapterName = name;
        return JsonResults.object(response, "add_adapter_to_sampler response");
    }

    /**
     * Samples completions and blocks until the server task reaches a terminal
     * state.
     *
     * <p>When {@code token_only} is false the server does not echo the request's
     * media or {@code user_data}; this client merges those keys back into each
     * {@code new_input_feature}, matching the Python client.
     */
    public List<SampleResult> sample(SampleRequest request) {
        Map<String, Object> samplingParams = new LinkedHashMap<>();
        if (request.samplingParams() != null) {
            samplingParams.putAll(request.samplingParams());
        }
        if (request.numSamples() != 1) {
            Object existing = samplingParams.get("num_samples");
            if (existing != null && intValue(existing) != request.numSamples()) {
                throw new TwinkleValidationException("num_samples conflicts with samplingParams.num_samples");
            }
            samplingParams.put("num_samples", request.numSamples());
        }

        Map<String, Object> body = new LinkedHashMap<>();
        body.put("inputs", request.inputs());
        if (!samplingParams.isEmpty()) {
            body.put("sampling_params", samplingParams);
        }
        String effectiveAdapter = request.adapterName().isBlank() ? adapterName : request.adapterName();
        body.put("adapter_name", effectiveAdapter == null ? "" : effectiveAdapter);
        if (request.adapterUri() != null) {
            body.put("adapter_uri", request.adapterUri());
        }
        body.put("token_only", request.tokenOnly());
        if (request.requireDeployedAdapter() != null) {
            body.put("require_deployed_adapter", request.requireDeployedAdapter());
        }
        if (request.clientSampleId() != null) {
            UUID clientSampleId;
            try {
                clientSampleId = UUID.fromString(request.clientSampleId());
            } catch (IllegalArgumentException error) {
                throw new TwinkleValidationException("clientSampleId must be a UUID");
            }
            if (clientSampleId.version() != 4) {
                throw new TwinkleValidationException(
                    "clientSampleId must be a version-4 UUID: the protocol field is UUID4");
            }
            body.put("client_sample_id", clientSampleId.toString());
        }

        if (request.clientSampleId() != null && request.idempotencyKey() != null) {
            throw new TwinkleValidationException(
                    "Use either clientSampleId or idempotencyKey, not both");
        }
        Map<String, String> headers = Map.of();
        if (request.clientSampleId() == null && idempotencySupported) {
            String key = request.idempotencyKey() != null
                    ? request.idempotencyKey()
                    : UUID.randomUUID().toString().replace("-", "");
            headers = Map.of("Idempotency-Key", key);
        } else if (request.idempotencyKey() != null) {
            throw new TwinkleValidationException("This server does not support sample idempotency");
        }

        JsonElement result = future.await(transport.post(basePath + "/sample", body, headers));
        JsonObject value = JsonResults.object(result, "sample result");
        if (!value.has("samples") || !value.get("samples").isJsonArray()) {
            throw new TwinkleProtocolException("Sample result is missing the 'samples' array");
        }
        JsonArray samples = value.getAsJsonArray("samples");
        if (!request.tokenOnly()) {
            if (samples.size() != request.inputs().size()) {
                throw new TwinkleProtocolException(
                        "Server response count does not match the input batch: "
                                + samples.size() + " != " + request.inputs().size());
            }
            restoreMedia(request.inputs(), samples);
        }
        List<SampleResult> results = new ArrayList<>();
        for (JsonElement sample : samples) {
            results.add(parseSample(sample.getAsJsonObject()));
        }
        return List.copyOf(results);
    }

    /** Sets the sampler's template; template arguments go to {@code init_kwargs}. */
    public void setTemplate(String templateClass, String adapter, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("template_cls", require(templateClass, "templateClass"));
        body.put("adapter_name", adapter == null ? "" : adapter);
        Map<String, Object> init = new LinkedHashMap<>();
        if (options != null) {
            init.putAll(options);
        }
        body.put("init_kwargs", init);
        transport.post(basePath + "/set_template", body);
    }

    /** Applies a sampler patch. 5.0 has no {@code adapter_name} field here. */
    public void applyPatch(String patchClass) {
        applyPatch(patchClass, Map.of());
    }

    public void applyPatch(String patchClass, Map<String, ?> initKwargs) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("patch_cls", require(patchClass, "patchClass"));
        Map<String, Object> init = new LinkedHashMap<>();
        if (initKwargs != null) {
            init.putAll(initKwargs);
        }
        body.put("init_kwargs", init);
        transport.post(basePath + "/apply_patch", body);
    }

    @Override
    public void close() {
        // The sampler is released with the session on the server side.
    }

    private static void restoreMedia(List<JsonElement> originals, JsonArray samples) {
        for (int index = 0; index < samples.size(); index++) {
            JsonElement original = originals.get(index);
            if (original == null || !original.isJsonObject()) {
                continue;
            }
            JsonObject sample = samples.get(index).getAsJsonObject();
            JsonArray sequences = sample.has("sequences") ? sample.getAsJsonArray("sequences") : new JsonArray();
            for (JsonElement item : sequences) {
                JsonObject sequence = item.getAsJsonObject();
                if (!sequence.has("new_input_feature") || sequence.get("new_input_feature").isJsonNull()) {
                    throw new TwinkleProtocolException(
                            "Server omitted a complete trajectory from a normal sample response");
                }
                JsonObject feature = sequence.getAsJsonObject("new_input_feature");
                for (String key : MEDIA_KEYS) {
                    if (original.getAsJsonObject().has(key) && !feature.has(key)) {
                        feature.add(key, original.getAsJsonObject().get(key).deepCopy());
                    }
                }
            }
        }
    }

    private static SampleResult parseSample(JsonObject value) {
        List<SampledSequence> sequences = new ArrayList<>();
        JsonArray items = value.has("sequences") ? value.getAsJsonArray("sequences") : new JsonArray();
        for (JsonElement item : items) {
            JsonObject sequence = item.getAsJsonObject();
            List<Integer> tokens = new ArrayList<>();
            if (sequence.has("tokens") && sequence.get("tokens").isJsonArray()) {
                for (JsonElement token : sequence.getAsJsonArray("tokens")) {
                    tokens.add(token.getAsInt());
                }
            }
            sequences.add(new SampledSequence(
                    string(sequence, "stop_reason"),
                    List.copyOf(tokens),
                    sequence.has("logprobs") ? sequence.get("logprobs") : null,
                    string(sequence, "decoded"),
                    string(sequence, "text"),
                    sequence.has("new_input_feature") && sequence.get("new_input_feature").isJsonObject()
                            ? sequence.getAsJsonObject("new_input_feature")
                            : null,
                    sequence.has("routed_experts") ? sequence.get("routed_experts") : null,
                    sequence.has("sampling_masks") ? sequence.get("sampling_masks") : null,
                    sequence));
        }
        List<Integer> promptTokenIds = null;
        if (value.has("prompt_token_ids") && value.get("prompt_token_ids").isJsonArray()) {
            promptTokenIds = new ArrayList<>();
            for (JsonElement token : value.getAsJsonArray("prompt_token_ids")) {
                promptTokenIds.add(token.getAsInt());
            }
        }
        return new SampleResult(sequences, promptTokenIds, value);
    }

    private static int intValue(Object value) {
        if (value instanceof Number number) {
            return number.intValue();
        }
        return Integer.parseInt(String.valueOf(value));
    }

    private static String string(JsonObject value, String key) {
        return value.has(key) && !value.get(key).isJsonNull() ? value.get(key).getAsString() : null;
    }

    private static String require(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        return value;
    }

    private static String stripScheme(String value) {
        int index = value.indexOf("://");
        return index >= 0 ? value.substring(index + 3) : value;
    }

    private static String encodeSegment(String value) {
        return java.net.URLEncoder.encode(value, java.nio.charset.StandardCharsets.UTF_8)
                .replace("+", "%20")
                .replace("%2F", "/");
    }
}
