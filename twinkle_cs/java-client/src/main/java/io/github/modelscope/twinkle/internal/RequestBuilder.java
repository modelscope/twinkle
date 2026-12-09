package io.github.modelscope.twinkle.internal;

import io.github.modelscope.twinkle.exception.TwinkleValidationException;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * Routes caller options into a strict 5.0 request body.
 *
 * <p>The 5.0 request models are {@code extra='forbid'}. Plugin constructor
 * arguments, loss arguments and processor call arguments therefore have a
 * declared home ({@code init_kwargs}, {@code loss_kwargs}, {@code
 * call_kwargs}); a name that is neither declared nor routable is a local
 * validation error instead of a server 422.
 */
public final class RequestBuilder {

    private RequestBuilder() {
    }

    /**
     * Copies {@code base}, then places every non-null option either at the top
     * level (when declared) or inside {@code passthroughKey}.
     *
     * @param base           request body under construction
     * @param options        caller options; may be null
     * @param declared       option names that are real top-level fields
     * @param passthroughKey destination for the remaining names; null forbids them
     * @return {@code base}, for chaining
     */
    public static Map<String, Object> route(Map<String, Object> base, Map<String, ?> options,
                                            Set<String> declared, String passthroughKey) {
        if (options == null || options.isEmpty()) {
            return base;
        }
        Map<String, Object> routed = new LinkedHashMap<>();
        for (Map.Entry<String, ?> entry : options.entrySet()) {
            String name = entry.getKey();
            Object value = entry.getValue();
            if (name == null || value == null) {
                continue;
            }
            if (declared != null && declared.contains(name)) {
                base.put(name, value);
            } else if (passthroughKey == null) {
                throw new TwinkleValidationException(
                        "Unknown argument '" + name + "'; known fields: " + declared);
            } else {
                routed.put(name, value);
            }
        }
        if (!routed.isEmpty()) {
            Object existing = base.get(passthroughKey);
            Map<String, Object> merged = new LinkedHashMap<>();
            if (existing instanceof Map<?, ?> map) {
                map.forEach((key, value) -> merged.put(String.valueOf(key), value));
            } else if (existing != null) {
                throw new TwinkleValidationException(
                        passthroughKey + " must be a mapping, got " + existing.getClass().getName());
            }
            for (String name : routed.keySet()) {
                if (merged.containsKey(name)) {
                    throw new TwinkleValidationException(
                            "Argument '" + name + "' was passed both directly and inside " + passthroughKey);
                }
            }
            merged.putAll(routed);
            base.put(passthroughKey, merged);
        }
        return base;
    }
}
