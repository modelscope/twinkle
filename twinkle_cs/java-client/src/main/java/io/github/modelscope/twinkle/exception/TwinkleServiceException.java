package io.github.modelscope.twinkle.exception;

import com.google.gson.JsonArray;

import java.net.URI;

/**
 * An HTTP 4xx/5xx reply from a Twinkle endpoint (other than 410).
 *
 * <p>5.0 replies with a structured {@code ErrorPayload} at the top level:
 * {@code error / category / error_code / request_id / details / traceback}.
 * The HTTP status and the {@code error_code} are deliberately separate values:
 * an execution-time task failure is delivered over HTTP 200, so the two only
 * coincide for request-time rejections.
 */
public class TwinkleServiceException extends TwinkleException {

    private final int statusCode;
    private final URI endpoint;
    private final String requestId;
    private final String serviceDetail;
    private final Integer errorCode;
    private final String category;
    private final JsonArray details;
    private final String traceback;

    public TwinkleServiceException(int statusCode, URI endpoint, String requestId, String detail) {
        this(statusCode, endpoint, requestId, detail, null, "unknown", null, null);
    }

    public TwinkleServiceException(int statusCode, URI endpoint, String requestId, String detail,
                                   Integer errorCode, String category, JsonArray details, String traceback) {
        super(statusCode + " Error for url: " + endpoint + "\nServer detail:\n" + detail);
        this.statusCode = statusCode;
        this.endpoint = endpoint;
        this.requestId = requestId;
        this.serviceDetail = detail;
        this.errorCode = errorCode;
        this.category = category == null ? "unknown" : category;
        this.details = details == null ? new JsonArray() : details.deepCopy();
        this.traceback = traceback;
    }

    public int statusCode() {
        return statusCode;
    }

    public URI endpoint() {
        return endpoint;
    }

    public String requestId() {
        return requestId;
    }

    public String serviceDetail() {
        return serviceDetail;
    }

    /** The server-side {@code error_code}, when the body carried one. */
    public Integer errorCode() {
        return errorCode;
    }

    /** One of {@code unknown}, {@code user}, {@code server}. */
    public String category() {
        return category;
    }

    /** Per-field validation details, empty when the server sent none. */
    public JsonArray details() {
        return details.deepCopy();
    }

    /** Server traceback; only present for {@code category=server}. */
    public String traceback() {
        return traceback;
    }
}
