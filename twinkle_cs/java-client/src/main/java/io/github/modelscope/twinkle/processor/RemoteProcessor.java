package io.github.modelscope.twinkle.processor;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.transport.HttpTransport;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Shared call wrapper for every remote processor.
 *
 * <p>5.0 puts method arguments inside {@code call_kwargs}, so the generic
 * envelope itself stays strict and a misspelt {@code processor_id} or
 * {@code function} fails loudly instead of being treated as an argument.
 */
abstract class RemoteProcessor {

    protected final HttpTransport transport;
    protected final String processorId;

    RemoteProcessor(HttpTransport transport, String processorId) {
        this.transport = transport;
        this.processorId = processorId;
    }

    public String processorId() {
        return processorId;
    }

    protected JsonElement call(String function, Map<String, ?> arguments) {
        return call(function, arguments, null);
    }

    protected JsonElement call(String function, Map<String, ?> arguments, Duration timeout) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("processor_id", processorId);
        body.put("function", function);
        body.put("call_kwargs", arguments == null ? Map.of() : arguments);
        JsonObject response = JsonResults.object(
                timeout == null
                        ? transport.post("/processor/twinkle/call", body).body()
                        : transport.post("/processor/twinkle/call", body, Map.of(), timeout).body(),
                "processor call response");
        if (!response.has("result")) {
            throw new TwinkleProtocolException("Processor call response is missing 'result'");
        }
        return response.get("result");
    }
}
