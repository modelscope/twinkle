package io.github.modelscope.twinkle.exception;

import java.net.URI;

/**
 * Indicates that a remote iterator was exhausted with HTTP status 410.
 *
 */
public final class TwinkleIterationExhaustedException extends TwinkleException {

    private final URI endpoint;

    public TwinkleIterationExhaustedException(URI endpoint, String detail) {
        super(detail);
        this.endpoint = endpoint;
    }

    public URI endpoint() {
        return endpoint;
    }
}
