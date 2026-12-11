package io.github.modelscope.twinkle.exception;

/**
 * The client stopped waiting after {@code totalTimeout}.
 *
 * <p>Distinct from {@link TaskRecordLostException}: the task is guaranteed to
 * reach a terminal state on the server, this only means the caller gave up.
 */
public final class TaskWaitTimeoutException extends TwinkleException {

    private final String requestId;
    private final long waitedMillis;

    public TaskWaitTimeoutException(String requestId, long waitedMillis) {
        super("Timed out after " + waitedMillis + "ms waiting for task " + requestId);
        this.requestId = requestId;
        this.waitedMillis = waitedMillis;
    }

    public String requestId() {
        return requestId;
    }

    public long waitedMillis() {
        return waitedMillis;
    }
}
