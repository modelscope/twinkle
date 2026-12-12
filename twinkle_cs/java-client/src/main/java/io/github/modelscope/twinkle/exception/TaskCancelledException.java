package io.github.modelscope.twinkle.exception;

/** A task reached the {@code cancelled} terminal state (HTTP 200). */
public final class TaskCancelledException extends TwinkleException {

    private final String requestId;
    private final Integer errorCode;

    public TaskCancelledException(String message, String requestId, Integer errorCode) {
        super(message);
        this.requestId = requestId;
        this.errorCode = errorCode;
    }

    public String requestId() {
        return requestId;
    }

    public Integer errorCode() {
        return errorCode;
    }
}
