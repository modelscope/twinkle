package io.github.modelscope.twinkle.runs;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.internal.ResponseMapper;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.types.Checkpoint;
import io.github.modelscope.twinkle.types.CheckpointPath;
import io.github.modelscope.twinkle.types.Cursor;
import io.github.modelscope.twinkle.types.DeleteCheckpointResult;
import io.github.modelscope.twinkle.types.TrainingRun;
import io.github.modelscope.twinkle.types.WeightsInfo;

import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Training run and checkpoint queries. */
public final class TrainingRunsClient {

    private final HttpTransport transport;
    private final String prefix;

    public TrainingRunsClient(HttpTransport transport, String prefix) {
        this.transport = transport;
        this.prefix = prefix;
    }

    public Page list(int limit, int offset) {
        if (limit <= 0 || offset < 0) {
            throw new IllegalArgumentException("limit must be greater than 0 and offset must not be negative");
        }
        JsonObject body = JsonResults.object(
                transport.get(prefix + "/training_runs", Map.of("limit", limit, "offset", offset)).body(),
                "training_runs response");
        if (!body.has("training_runs") || !body.get("training_runs").isJsonArray()) {
            throw new io.github.modelscope.twinkle.exception.TwinkleProtocolException(
                    "training_runs response is missing the 'training_runs' array");
        }
        List<TrainingRun> runs = new ArrayList<>();
        for (JsonElement item : body.getAsJsonArray("training_runs")) {
            runs.add(toRun(item.getAsJsonObject()));
        }
        JsonObject cursor = body.has("cursor") ? body.getAsJsonObject("cursor") : new JsonObject();
        return new Page(
                List.copyOf(runs),
                new Cursor(
                        intValue(cursor, "limit"),
                        intValue(cursor, "offset"),
                        intValue(cursor, "total_count")));
    }

    public TrainingRun get(String runId) {
        return toRun(JsonResults.object(
                transport.get(prefix + "/training_runs/" + encodeSegment(runId), Map.of()).body(),
                "training run response"));
    }

    public List<Checkpoint> listCheckpoints(String runId) {
        JsonObject body = JsonResults.object(
                transport.get(prefix + "/training_runs/" + encodeSegment(runId) + "/checkpoints", Map.of()).body(),
                "checkpoints response");
        JsonArray values = body.getAsJsonArray("checkpoints");
        List<Checkpoint> result = new ArrayList<>();
        for (JsonElement item : values) {
            result.add(toCheckpoint(item.getAsJsonObject()));
        }
        return List.copyOf(result);
    }

    public CheckpointPath checkpointPath(String runId, String checkpointId) {
        String path = prefix + "/checkpoint_path/" + encodeSegment(runId) + "/" + encodePath(checkpointId);
        return ResponseMapper.checkpointPath(
                JsonResults.object(transport.get(path, Map.of()).body(), "checkpoint path response"),
                runId,
                checkpointId);
    }

    public DeleteCheckpointResult deleteCheckpoint(String runId, String checkpointId) {
        return deleteCheckpoint(runId, checkpointId, false);
    }

    /**
     * Deletes a checkpoint.
     *
     * @param missingOk accept an absent checkpoint after the server verifies run ownership
     */
    public DeleteCheckpointResult deleteCheckpoint(String runId, String checkpointId, boolean missingOk) {
        String path = prefix + "/training_runs/" + encodeSegment(runId)
                + "/checkpoints/" + encodePath(checkpointId);
        Map<String, ?> query = missingOk ? Map.of("missing_ok", true) : Map.of();
        return ResponseMapper.deleteCheckpoint(
                JsonResults.object(transport.delete(path, query).body(), "delete checkpoint response"));
    }

    public WeightsInfo weightsInfo(String twinklePath) {
        return ResponseMapper.weightsInfo(JsonResults.object(
                transport.post(prefix + "/weights_info", Map.of("twinkle_path", twinklePath)).body(),
                "weights_info response"));
    }

    public String latestCheckpointPath(String runId) {
        List<Checkpoint> checkpoints = listCheckpoints(runId);
        return checkpoints.isEmpty()
                ? null
                : checkpointPath(runId, checkpoints.get(checkpoints.size() - 1).checkpointId()).path();
    }

    private static TrainingRun toRun(JsonObject value) {
        return new TrainingRun(
                JsonResults.string(value, "training_run_id"),
                JsonResults.string(value, "base_model"),
                JsonResults.string(value, "model_owner"),
                value);
    }

    private static Checkpoint toCheckpoint(JsonObject value) {
        return new Checkpoint(
                JsonResults.string(value, "checkpoint_id"),
                JsonResults.string(value, "checkpoint_type"),
                JsonResults.string(value, "twinkle_path"),
                value);
    }

    private static int intValue(JsonObject value, String key) {
        return value.has(key) ? value.get(key).getAsInt() : 0;
    }

    private static String encodeSegment(String value) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("identifier must not be blank");
        }
        return URLEncoder.encode(value, StandardCharsets.UTF_8).replace("+", "%20");
    }

    /** Encodes each segment but keeps the separators that the {@code :path} route needs. */
    private static String encodePath(String value) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("checkpointId must not be blank");
        }
        String[] segments = value.split("/", -1);
        StringBuilder result = new StringBuilder();
        for (int index = 0; index < segments.length; index++) {
            if (index > 0) {
                result.append('/');
            }
            result.append(URLEncoder.encode(segments[index], StandardCharsets.UTF_8).replace("+", "%20"));
        }
        return result.toString();
    }

    /** One page of training runs. */
    public record Page(List<TrainingRun> runs, Cursor cursor) {
    }
}
