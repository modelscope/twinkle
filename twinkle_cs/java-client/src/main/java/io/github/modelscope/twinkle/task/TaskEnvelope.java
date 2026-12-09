package io.github.modelscope.twinkle.task;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;

/**
 * One lifecycle reply, shared by every submit endpoint and by
 * {@code retrieve_future}.
 *
 * <p>Success and failure live in different fields but the same meaning on both
 * endpoints: {@code result} is set iff the status is {@code completed} and
 * {@code error} is set iff it is {@code failed}. A task that fails inside the
 * server's inline fast path therefore looks exactly like one observed by
 * polling.
 *
 * @param requestId         correlation id
 * @param status            lifecycle status
 * @param result            endpoint-specific result, only for {@code completed}
 * @param error             structured failure, only for {@code failed}
 * @param queueState        scheduling hint, independent of the lifecycle status
 * @param queueStateReason  human readable reason for a paused queue
 * @param progress          latest upload snapshot
 * @param executionFinished whether tracked backend work has stopped
 * @param raw               the envelope as received, unknown fields preserved
 */
public record TaskEnvelope(String requestId, TaskStatus status, JsonElement result, ErrorPayload error,
                           String queueState, String queueStateReason, UploadProgress progress,
                           Boolean executionFinished, JsonObject raw) {

    public TaskEnvelope {
        if (requestId == null || requestId.isBlank()) {
            throw new TwinkleProtocolException("Task envelope is missing 'request_id'");
        }
        if (status == null) {
            throw new TwinkleProtocolException("Task envelope is missing 'status'");
        }
        raw = raw == null ? new JsonObject() : raw.deepCopy();
    }

    public boolean terminal() {
        return status.terminal();
    }

    public static TaskEnvelope parse(JsonElement element) {
        if (element == null || !element.isJsonObject()) {
            throw new TwinkleProtocolException("Expected a task envelope JSON object");
        }
        JsonObject value = element.getAsJsonObject();
        JsonElement result = value.has("result") && !value.get("result").isJsonNull()
                ? value.get("result")
                : null;
        ErrorPayload error = value.has("error") ? ErrorPayload.from(value.get("error")) : null;
        UploadProgress progress = value.has("progress") ? UploadProgress.from(value.get("progress")) : null;
        Boolean executionFinished = value.has("execution_finished") && !value.get("execution_finished").isJsonNull()
                ? value.get("execution_finished").getAsBoolean()
                : null;
        return new TaskEnvelope(
                string(value, "request_id"),
                TaskStatus.fromWire(string(value, "status")),
                result,
                error,
                string(value, "queue_state"),
                string(value, "queue_state_reason"),
                progress,
                executionFinished,
                value);
    }

    private static String string(JsonObject value, String name) {
        return value.has(name) && !value.get(name).isJsonNull() ? value.get(name).getAsString() : null;
    }
}
