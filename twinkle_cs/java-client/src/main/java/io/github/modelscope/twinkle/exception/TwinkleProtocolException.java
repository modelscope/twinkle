package io.github.modelscope.twinkle.exception;

/** The server response is not valid Twinkle JSON. */
public final class TwinkleProtocolException extends TwinkleException {

    public TwinkleProtocolException(String message) {
        super(message);
    }

    public TwinkleProtocolException(String message, Throwable cause) {
        super(message, cause);
    }
}
