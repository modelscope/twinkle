package io.github.modelscope.twinkle.processor;

import com.google.gson.JsonElement;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.types.DatasetKind;
import io.github.modelscope.twinkle.types.DatasetMeta;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;

/** Remote dataset operations. */
public final class DatasetClient extends RemoteProcessor {

    private static final Duration ENCODE_TIMEOUT = Duration.ofSeconds(600);

    private final DatasetKind kind;

    DatasetClient(HttpTransport transport, String id, DatasetKind kind) {
        super(transport, id);
        this.kind = kind;
    }

    public DatasetKind kind() {
        return kind;
    }

    public JsonElement setTemplate(String templateFunction, Map<String, ?> options) {
        String field = kind == DatasetKind.ITERABLE_PACKING_DATASET ? "template_cls" : "template_func";
        return call("set_template", merge(values(field, templateFunction), options));
    }

    public JsonElement encode(boolean addGenerationPrompt, Map<String, ?> options) {
        return encode(addGenerationPrompt, options, ENCODE_TIMEOUT);
    }

    public JsonElement encode(boolean addGenerationPrompt, Map<String, ?> options, Duration timeout) {
        return call("encode", merge(Map.of("add_generation_prompt", addGenerationPrompt), options), timeout);
    }

    public JsonElement check(Map<String, ?> options) {
        return call("check", options);
    }

    public JsonElement castColumn(String column, boolean decode) {
        return call("cast_column", Map.of("column", column, "decode", decode));
    }

    public JsonElement map(String function, DatasetMeta meta, Map<String, ?> initArgs, Map<String, ?> options) {
        return call("map", merge(
                values("preprocess_func", function, "dataset_meta", meta, "init_args", initArgs),
                options));
    }

    public JsonElement filter(String function, DatasetMeta meta, Map<String, ?> initArgs, Map<String, ?> options) {
        return call("filter", merge(
                values("filter_func", function, "dataset_meta", meta, "init_args", initArgs),
                options));
    }

    public JsonElement addDataset(DatasetMeta meta, Map<String, ?> options) {
        return call("add_dataset", merge(Map.of("dataset_meta", meta), options));
    }

    public JsonElement mixDataset(boolean interleave) {
        return call("mix_dataset", Map.of("interleave", interleave));
    }

    public JsonElement saveAs(String outputPath, String format, int batchSize, String mode,
                              Map<String, ?> options) {
        return call("save_as", merge(
                values("output_path", outputPath, "format", format, "batch_size", batchSize, "mode", mode),
                options));
    }

    public JsonElement flushSave() {
        return call("flush_save", Map.of());
    }

    public JsonElement getItem(int index) {
        String argument = kind == DatasetKind.PACKING_DATASET ? "index" : "idx";
        return call("__getitem__", Map.of(argument, index));
    }

    public int length() {
        return call("__len__", Map.of()).getAsInt();
    }

    private static Map<String, Object> merge(Map<String, ?> first, Map<String, ?> second) {
        Map<String, Object> result = new LinkedHashMap<>();
        result.putAll(first);
        if (second != null) {
            result.putAll(second);
        }
        return result;
    }

    private static Map<String, Object> values(Object... pairs) {
        Map<String, Object> result = new LinkedHashMap<>();
        for (int index = 0; index < pairs.length; index += 2) {
            result.put((String) pairs[index], pairs[index + 1]);
        }
        return result;
    }
}
