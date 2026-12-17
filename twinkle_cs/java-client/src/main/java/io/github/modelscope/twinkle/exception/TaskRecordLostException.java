package io.github.modelscope.twinkle.exception;

/**
 * {@code retrieve_future} returned 404 for a whole run of attempts.
 *
 * <p>Points at the state layer (a Redis blip or an actor restart) rather than a
 * slow task, so the operator response differs from a plain wait timeout.
 */
public final class TaskRecordLostException extends TwinkleException {

    private final String requestId;

    public TaskRecordLostException(String requestId) {
        super("Task record for " + requestId + " was not found after repeated retries");
        this.requestId = requestId;
    }

    public String requestId() {
        return requestId;
    }
}
