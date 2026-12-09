package io.github.modelscope.twinkle.task;

import io.github.modelscope.twinkle.exception.TwinkleProtocolException;

/** Canonical task states shared by the submit and retrieve endpoints. */
public enum TaskStatus {
    PENDING,
    QUEUED,
    RUNNING,
    COMPLETED,
    FAILED,
    CANCELLED;

    public static TaskStatus fromWire(String value) {
        if (value == null || value.isBlank()) {
            throw new TwinkleProtocolException("Task envelope is missing 'status'");
        }
        try {
            return valueOf(value.trim().toUpperCase(java.util.Locale.ROOT));
        } catch (IllegalArgumentException error) {
            throw new TwinkleProtocolException("Unknown task status: " + value, error);
        }
    }

    public boolean terminal() {
        return this == COMPLETED || this == FAILED || this == CANCELLED;
    }
}
