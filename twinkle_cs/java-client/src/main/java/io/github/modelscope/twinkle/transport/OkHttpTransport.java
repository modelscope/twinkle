package io.github.modelscope.twinkle.transport;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.github.modelscope.twinkle.config.ClientConfig;
import io.github.modelscope.twinkle.exception.TwinkleIterationExhaustedException;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.exception.TwinkleServiceException;
import io.github.modelscope.twinkle.exception.TwinkleTransportException;
import okhttp3.Call;
import okhttp3.HttpUrl;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

import java.io.IOException;
import java.net.ConnectException;
import java.net.NoRouteToHostException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/**
 * Synchronous OkHttp transport for the 5.0 protocol.
 *
 * <p>Responsibilities kept in one place: URL normalisation, request identity
 * headers (a fresh {@code x-request-id} per logical call), retries for
 * idempotent methods only, and mapping the server's structured
 * {@code ErrorPayload} onto {@link TwinkleServiceException}.
 */
public final class OkHttpTransport implements HttpTransport {

    private static final MediaType JSON = MediaType.get("application/json; charset=utf-8");
    private static final int MAX_RESPONSE_BODY_BYTES = 64 * 1024 * 1024;

    private final ClientConfig config;
    private final OkHttpClient client;
    private final TwinkleJsonCodec codec = new TwinkleJsonCodec();
    private final RetryPolicy retryPolicy;
    private final String clientId = UUID.randomUUID().toString().replace("-", "");
    private volatile String sessionId;

    public OkHttpTransport(ClientConfig config) {
        this(config, RetryPolicy.defaults());
    }

    public OkHttpTransport(ClientConfig config, RetryPolicy retryPolicy) {
        this.config = config;
        this.retryPolicy = retryPolicy;
        this.client = new OkHttpClient.Builder()
            .connectTimeout(config.connectTimeout())
            .readTimeout(config.requestTimeout())
            .writeTimeout(config.requestTimeout())
            .callTimeout(config.requestTimeout())
            .followRedirects(false)
            .followSslRedirects(false)
            .retryOnConnectionFailure(false)
            .build();
    }

    @Override
    public TransportResponse get(String path, Map<String, ?> query) {
        return get(path, query, config.requestTimeout());
    }

    @Override
    public TransportResponse get(String path, Map<String, ?> query, Duration timeout) {
        HttpUrl.Builder url = url(path).newBuilder();
        if (query != null) {
            query.forEach((key, value) -> {
                if (value != null) {
                    url.addQueryParameter(key, String.valueOf(value));
                }
            });
        }
        return execute(new Request.Builder().url(url.build()).get(), Map.of(), timeout, true);
    }

    @Override
    public TransportResponse post(String path, Object payload) {
        return post(path, payload, Map.of(), config.requestTimeout());
    }

    @Override
    public TransportResponse post(String path, Object payload, Map<String, String> headers) {
        return post(path, payload, headers, config.requestTimeout());
    }

    @Override
    public TransportResponse post(String path, Object payload, Map<String, String> headers, Duration timeout) {
        String body = codec.gson().toJson(codec.encode(payload));
        return postJson(path, body, headers, timeout);
    }

    @Override
    public TransportResponse postJson(String path, String json, Map<String, String> headers, Duration timeout) {
        RequestBody body = RequestBody.create(json, JSON);
        return execute(new Request.Builder().url(url(path)).post(body), headers, timeout, false);
    }

    @Override
    public TransportResponse delete(String path, Map<String, ?> query) {
        HttpUrl.Builder url = url(path).newBuilder();
        if (query != null) {
            query.forEach((key, value) -> {
                if (value != null) {
                    url.addQueryParameter(key, String.valueOf(value));
                }
            });
        }
        return execute(new Request.Builder().url(url.build()).delete(), Map.of(), config.requestTimeout(), true);
    }

    @Override
    public void setSessionId(String sessionId) {
        this.sessionId = sessionId;
    }

    @Override
    public String sessionId() {
        return sessionId;
    }

    @Override
    public void close() {
        client.dispatcher().executorService().shutdown();
        client.connectionPool().evictAll();
    }

    private HttpUrl url(String path) {
        String normalized = path.startsWith("/") ? path : "/" + path;
        HttpUrl parsed = HttpUrl.parse(config.apiBaseUrl() + normalized);
        if (parsed == null) {
            throw new IllegalArgumentException("Invalid request URL: " + path);
        }
        return parsed;
    }

    private TransportResponse execute(Request.Builder template, Map<String, String> extraHeaders,
                                      Duration timeout, boolean idempotent) {
        String token = requireToken();
        String requestId = UUID.randomUUID().toString().replace("-", "");
        int maxAttempts = idempotent ? retryPolicy.maxAttempts() : 1;
        for (int attempt = 1; ; attempt++) {
            Request request = buildRequest(template, token, requestId, extraHeaders);
            Response response;
            try {
                response = call(request, timeout);
            } catch (IOException error) {
                if (attempt < maxAttempts && !Thread.currentThread().isInterrupted()
                    && connectionFailure(error)) {
                    sleep(retryPolicy.backoff(attempt + 1));
                    continue;
                }
                throw new TwinkleTransportException("HTTP request failed: " + request.url(), error);
            }
            try (response) {
                URI endpoint = response.request().url().uri();
                String text;
                try {
                    text = readBody(response);
                } catch (IOException error) {
                    throw new TwinkleTransportException(
                        "Failed to read the response from " + request.url(), error);
                }
                int status = response.code();
                if (status == 410) {
                    throw new TwinkleIterationExhaustedException(endpoint, detail(text));
                }
                if (!response.isSuccessful()) {
                    if (attempt < maxAttempts && retryPolicy.retryableStatus(status)) {
                        int nextAttempt = attempt + 1;
                        Duration delay = retryAfter(response)
                            .orElseGet(() -> retryPolicy.backoff(nextAttempt));
                        sleep(delay);
                        continue;
                    }
                    throw serviceException(status, text, endpoint);
                }
                return new TransportResponse(parse(text, endpoint), status, headersOf(response));
            }
        }
    }


    private static boolean connectionFailure(IOException error) {
        if (error instanceof ConnectException || error instanceof UnknownHostException
            || error instanceof NoRouteToHostException) {
            return true;
        }
        return error instanceof SocketTimeoutException
            && String.valueOf(error.getMessage()).toLowerCase(Locale.ROOT).contains("connect");
    }


    private static Optional<Duration> retryAfter(Response response) {
        String value = response.header("Retry-After");
        if (value == null || value.isBlank()) {
            return Optional.empty();
        }
        try {
            return Optional.of(Duration.ofSeconds(Math.max(0L, Long.parseLong(value.trim()))));
        } catch (NumberFormatException ignored) {
            try {
                ZonedDateTime at = ZonedDateTime.parse(value.trim(), DateTimeFormatter.RFC_1123_DATE_TIME);
                return Optional.of(Duration.ofMillis(Math.max(0L,
                    at.toInstant().toEpochMilli() - System.currentTimeMillis())));
            } catch (DateTimeParseException alsoIgnored) {
                return Optional.empty();
            }
        }
    }

    private Request buildRequest(Request.Builder template, String token, String requestId,
                                 Map<String, String> extraHeaders) {
        Request.Builder builder = template.build().newBuilder()
            .header("Authorization", "Bearer " + token)
            .header("Twinkle-Authorization", "Bearer " + token)
            .header("x-request-id", requestId)
            .header("X-Twinkle-Client-Id", clientId);
        String currentSession = sessionId;
        if (currentSession != null && !currentSession.isBlank()) {
            builder.header("X-Twinkle-Session-Id", currentSession);
        }
        if (extraHeaders != null) {
            extraHeaders.forEach((name, value) -> {
                if (name != null && value != null) {
                    builder.header(name, value);
                }
            });
        }
        return builder.build();
    }

    private Response call(Request request, Duration timeout) throws IOException {
        OkHttpClient scoped = client.newBuilder()
            .connectTimeout(timeout)
            .readTimeout(timeout)
            .writeTimeout(timeout)
            .callTimeout(timeout)
            .build();
        return scoped.newCall(request).execute();
    }

    private String requireToken() {
        String token = config.apiKeySupplier().get();
        if (token == null || token.isBlank()) {
            throw new IllegalStateException("apiKey must not be blank");
        }
        return token;
    }

    private static Map<String, String> headersOf(Response response) {
        Map<String, String> headers = new LinkedHashMap<>();
        for (String name : response.headers().names()) {
            headers.put(name.toLowerCase(java.util.Locale.ROOT), response.header(name));
        }
        return headers;
    }

    private static JsonElement parse(String text, URI endpoint) {
        if (text == null || text.isBlank()) {
            return new JsonObject();
        }
        try {
            return JsonParser.parseString(text);
        } catch (RuntimeException error) {
            throw new TwinkleProtocolException("Server response is not valid JSON: " + endpoint, error);
        }
    }

    private static String readBody(Response response) throws IOException {
        if (response.body() == null) {
            return "";
        }
        long contentLength = response.body().contentLength();
        if (contentLength > MAX_RESPONSE_BODY_BYTES) {
            throw new TwinkleProtocolException(
                    "Server response body exceeds " + MAX_RESPONSE_BODY_BYTES + " bytes");
        }
        byte[] body = response.body().byteStream().readNBytes(MAX_RESPONSE_BODY_BYTES + 1);
        if (body.length > MAX_RESPONSE_BODY_BYTES) {
            throw new TwinkleProtocolException(
                    "Server response body exceeds " + MAX_RESPONSE_BODY_BYTES + " bytes");
        }
        return new String(body, StandardCharsets.UTF_8);
    }

    private static TwinkleServiceException serviceException(int status, String text, URI endpoint) {
        JsonObject body = null;
        try {
            JsonElement parsed = JsonParser.parseString(text);
            if (parsed.isJsonObject()) {
                body = parsed.getAsJsonObject();
            }
        } catch (RuntimeException ignored) {
            // Fall through: a non-JSON error body is reported verbatim.
        }
        String error = null;
        String category = "unknown";
        Integer errorCode = null;
        String bodyRequestId = null;
        String traceback = null;
        JsonArray details = null;
        if (body != null) {
            if (body.has("error") && !body.get("error").isJsonNull()) {
                error = body.get("error").getAsString();
            } else if (body.has("detail") && !body.get("detail").isJsonNull()) {
                JsonElement detail = body.get("detail");
                error = detail.isJsonPrimitive() ? detail.getAsString() : detail.toString();
            }
            if (body.has("category") && !body.get("category").isJsonNull()) {
                category = body.get("category").getAsString();
            }
            if (body.has("error_code") && !body.get("error_code").isJsonNull()) {
                errorCode = body.get("error_code").getAsInt();
            }
            if (body.has("request_id") && !body.get("request_id").isJsonNull()) {
                bodyRequestId = body.get("request_id").getAsString();
            }
            if (body.has("traceback") && !body.get("traceback").isJsonNull()) {
                traceback = body.get("traceback").getAsString();
            }
            if (body.has("details") && body.get("details").isJsonArray()) {
                details = body.getAsJsonArray("details").deepCopy();
            }
        }
        if (error == null || error.isBlank()) {
            error = text == null || text.isBlank() ? "Server did not provide error details" : text;
        }
        String message = status + " Error for url: " + endpoint + "\nServer detail:\n" + error;
        return new TwinkleServiceException(status, endpoint, bodyRequestId, error, errorCode, category, details,
                traceback);
    }

    private static String detail(String text) {
        try {
            JsonElement json = JsonParser.parseString(text);
            if (json.isJsonObject()) {
                JsonObject object = json.getAsJsonObject();
                if (object.has("error") && !object.get("error").isJsonNull()) {
                    return object.get("error").getAsString();
                }
                if (object.has("detail") && !object.get("detail").isJsonNull()) {
                    return object.get("detail").getAsString();
                }
            }
        } catch (RuntimeException ignored) {
            // Not JSON: use the raw body.
        }
        return text == null || text.isBlank() ? "Iterator exhausted" : text;
    }

    private static void sleep(Duration duration) {
        try {
            Thread.sleep(duration.toMillis());
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new TwinkleTransportException("Interrupted while retrying a request", error);
        }
    }
}
