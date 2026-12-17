package io.github.modelscope.twinkle.exception;

/**
 * A caller argument cannot be placed into the request model.
 *
 * <p>Raised before any HTTP request is sent, mirroring the Python client's
 * {@code TwinkleClientValidationError}. A {@link IllegalArgumentException} so
 * callers already validating arguments keep working.
 */
public final class TwinkleValidationException extends IllegalArgumentException {

    public TwinkleValidationException(String message) {
        super(message);
    }
}
