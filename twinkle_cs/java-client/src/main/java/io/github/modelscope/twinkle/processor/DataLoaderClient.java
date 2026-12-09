package io.github.modelscope.twinkle.processor;

import com.google.gson.JsonElement;
import io.github.modelscope.twinkle.exception.TwinkleIterationExhaustedException;
import io.github.modelscope.twinkle.transport.HttpTransport;

import java.util.Iterator;
import java.util.Map;
import java.util.NoSuchElementException;

/** Remote data loader that supports Java for-each iteration. */
public final class DataLoaderClient extends RemoteProcessor implements Iterable<JsonElement> {

    DataLoaderClient(HttpTransport transport, String id) {
        super(transport, id);
    }

    public int length() {
        return call("__len__", Map.of()).getAsInt();
    }

    public JsonElement setProcessor(String processorClass, Map<String, ?> options) {
        return call("set_processor", merge(Map.of("processor_cls", processorClass), options));
    }

    public JsonElement skipConsumedSamples(int count) {
        return call("skip_consumed_samples", Map.of("consumed_train_samples", count));
    }

    public JsonElement state() {
        return call("get_state", Map.of());
    }

    @Override
    public Iterator<JsonElement> iterator() {
        call("__iter__", Map.of());
        return new Iterator<>() {
            private boolean exhausted;
            private boolean fetched;
            private JsonElement next;

            /**
             * 预取下一个 batch：服务端数据耗尽时返回 StopIteration，
             * 这里将其转换为 {@code hasNext() == false}，使 for-each 正常结束。
             */
            private void fetchIfNeeded() {
                if (fetched || exhausted) {
                    return;
                }
                fetched = true;
                try {
                    next = call("__next__", Map.of());
                } catch (TwinkleIterationExhaustedException error) {
                    exhausted = true;
                    next = null;
                }
            }

            @Override
            public boolean hasNext() {
                fetchIfNeeded();
                return !exhausted;
            }

            @Override
            public JsonElement next() {
                fetchIfNeeded();
                if (exhausted) {
                    throw new NoSuchElementException("Iterator exhausted");
                }
                fetched = false;
                JsonElement result = next;
                next = null;
                return result;
            }
        };
    }

    private static Map<String, Object> merge(Map<String, ?> first, Map<String, ?> second) {
        Map<String, Object> result = new java.util.LinkedHashMap<>();
        result.putAll(first);
        if (second != null) {
            result.putAll(second);
        }
        return result;
    }
}
