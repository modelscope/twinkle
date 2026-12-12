package io.github.modelscope.twinkle.processor;

import com.google.gson.JsonElement;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.transport.JsonValue;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Remote input processor. */
public final class InputProcessorClient extends RemoteProcessor {

    InputProcessorClient(HttpTransport transport, String id) {
        super(transport, id);
    }

    /** Invokes the processor's {@code __call__} with its arguments in {@code call_kwargs}. */
    public JsonElement process(List<JsonElement> inputs, Map<String, ?> options) {
        Map<String, Object> arguments = new LinkedHashMap<>();
        arguments.put("inputs", inputs == null ? List.of() : inputs.stream().map(JsonValue::new).toList());
        if (options != null) {
            arguments.putAll(options);
        }
        return call("__call__", arguments);
    }
}
