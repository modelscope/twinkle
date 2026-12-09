package io.github.modelscope.twinkle.exception;

import com.google.gson.JsonArray;

/**
 * A task reached the {@code failed} terminal state.
 *
 * <p>The HTTP call succeeded (HTTP 200); the remote task failed. This is not a
 * {@link TwinkleServiceException}: the server's structured failure rides in
 * {@code TaskEnvelope.error}, not in the HTTP status.
 */
public final class TaskFailedException extends TwinkleException {

    private final String error;
    private final String category;
    private final int errorCode;
    private final String requestId;
    private final JsonArray details;
    private final String traceback;

    public TaskFailedException(String error, String category, Integer errorCode, String requestId,
                               JsonArray details, String traceback) {
        super(error);
        this.error = error;
        this.category = category == null ? "unknown" : category;
        this.errorCode = errorCode == null ? -1 : errorCode;
        this.requestId = requestId;
        this.details = details == null ? new JsonArray() : details.deepCopy();
        this.traceback = traceback;
    }

    public String error() {
        return error;
    }

    public String category() {
        return category;
    }

    public int errorCode() {
        return errorCode;
    }

    public String requestId() {
        return requestId;
    }

    public JsonArray details() {
        return details.deepCopy();
    }

    public String traceback() {
        return traceback;
    }
}
