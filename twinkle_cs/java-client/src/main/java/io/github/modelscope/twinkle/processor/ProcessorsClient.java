package io.github.modelscope.twinkle.processor;

import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.types.DatasetKind;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Creates remote datasets, data loaders and input processors.
 *
 * <p>5.0 request models keep dynamic constructor arguments inside
 * {@code init_kwargs}; spreading them over the top level is a 422.
 */
public final class ProcessorsClient {

    private final HttpTransport transport;

    public ProcessorsClient(HttpTransport transport, String ignoredRoutePrefix) {
        this.transport = transport;
    }

    public DatasetClient dataset(DatasetKind kind, Map<String, ?> options) {
        if (kind == null) {
            throw new IllegalArgumentException("kind must not be null");
        }
        String id = create("dataset", kind.serverClassName(), options);
        return new DatasetClient(transport, id, kind);
    }

    public DataLoaderClient dataLoader(String datasetProcessorId, Map<String, ?> options) {
        if (datasetProcessorId == null || datasetProcessorId.isBlank()) {
            throw new IllegalArgumentException("datasetProcessorId must not be blank");
        }
        Map<String, Object> init = new LinkedHashMap<>();
        init.put("dataset", datasetProcessorId);
        if (options != null) {
            init.putAll(options);
        }
        return new DataLoaderClient(transport, create("dataloader", "DataLoader", init));
    }

    public InputProcessorClient inputProcessor(Map<String, ?> options) {
        return new InputProcessorClient(transport, create("processor", "InputProcessor", options));
    }

    private String create(String processorType, String classType, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("processor_type", processorType);
        body.put("class_type", classType);
        body.put("init_kwargs", options == null ? Map.of() : options);
        JsonObject response = JsonResults.object(
                transport.post("/processor/twinkle/create", body).body(),
                "processor create response");
        String id = JsonResults.string(response, "processor_id");
        if (id == null) {
            throw new TwinkleProtocolException("Processor create response is missing 'processor_id'");
        }
        return id;
    }
}
