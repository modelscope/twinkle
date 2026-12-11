package io.github.modelscope.twinkle.model;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import io.github.modelscope.twinkle.exception.TwinkleException;
import io.github.modelscope.twinkle.exception.TwinkleProtocolException;
import io.github.modelscope.twinkle.exception.TwinkleValidationException;
import io.github.modelscope.twinkle.internal.JsonResults;
import io.github.modelscope.twinkle.internal.RequestBuilder;
import io.github.modelscope.twinkle.task.TaskFuture;
import io.github.modelscope.twinkle.transport.HttpTransport;
import io.github.modelscope.twinkle.types.LoraConfig;
import io.github.modelscope.twinkle.types.SaveResponse;

import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Synchronous operations for one remote training model.
 *
 * <p>5.0 lifecycle: {@code create} performs a {@code training_handles}
 * handshake, {@code add_adapter_to_model} returns an opaque {@code training_id},
 * and every subsequent call carries that id (plus a monotonic {@code seq_id}
 * for stateful operations). Every endpoint answers with a task envelope that
 * this client resolves through {@link TaskFuture}.
 */
public final class ModelClient implements AutoCloseable {

    private static final Set<String> SEQUENCED_ENDPOINTS = Set.of(
        "forward_backward", "backward", "step", "lr_step", "clip_grad_and_step");

    private static final Set<String> ADD_ADAPTER_FIELDS = Set.of(
        "save_dir", "gradient_accumulation_steps", "init_kwargs");

    private static final Set<String> FORWARD_FIELDS = Set.of(
        "task", "temperature", "return_logits", "micro_batch_size", "gradient_accumulation_steps",
        "disable_lora", "router_replay_mode", "sampling_masks");

    private static final Set<String> FORWARD_BACKWARD_FIELDS = Set.of(
        "task", "temperature", "return_logits", "micro_batch_size", "gradient_accumulation_steps",
        "router_replay_mode", "sampling_masks", "sync_gradients", "loss_scale");

    private static final Set<String> FORWARD_ONLY_FIELDS = Set.of(
        "task", "temperature", "return_logits", "micro_batch_size", "gradient_accumulation_steps",
        "disable_lora", "router_replay_mode", "sampling_masks", "continuation_token_ids", "distillation_topk");

    private static final Set<String> SAVE_FIELDS = Set.of(
        "save_optimizer", "is_sampler", "consumed_train_samples", "merge_lora", "client_save_id");

    private static final Set<String> LOAD_FIELDS = Set.of(
        "load_optimizer", "no_load_optim", "no_load_rng", "strict");

    private static final Set<String> STEP_FIELDS = Set.of("optim_params", "gradient_accumulation_steps");
    private static final Set<String> LR_STEP_FIELDS = Set.of("increment", "gradient_accumulation_steps");
    private static final Set<String> GRAD_FIELDS = Set.of(
        "max_grad_norm", "norm_type", "gradient_accumulation_steps");

    private static final Duration CLOSE_WAIT = Duration.ofSeconds(5);
    private final HttpTransport transport;
    private final TaskFuture future;
    private final String modelId;
    private final String basePath;
    private final TrainingReleases releases;

    private final Map<String, TrainingHandle> handles = new ConcurrentHashMap<>();
    private final Map<String, AtomicLong> sequences = new ConcurrentHashMap<>();
    private final AtomicInteger completedStepCalls = new AtomicInteger();
    /**
     * Names whose create request is in flight; guarded by {@link #adapterLock}.
     */
    private final Set<String> creating = new HashSet<>();
    private final Object adapterLock = new Object();


    private volatile String adapterName;
    private volatile boolean created;
    private volatile boolean closed;
    /**
     * True once {@link #close()} started: no new training may be created.
     */
    private volatile boolean closing;
    private volatile SaveResponse lastCheckpoint;
    private final Object createLock = new Object();

    ModelClient(HttpTransport transport, TaskFuture future, String modelId, TrainingReleases releases) {
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalArgumentException("modelId must not be blank");
        }
        this.releases = releases;
        this.transport = transport;
        this.future = future;
        this.modelId = stripScheme(modelId);
        this.basePath = "/model/" + encodeSegment(this.modelId) + "/twinkle";
    }

    public String modelId() {
        return modelId;
    }

    public String adapterName() {
        return adapterName;
    }

    /**
     * Number of successful step / clip_grad_and_step replies on this object.
     */
    public int completedStepCalls() {
        return completedStepCalls.get();
    }
      /**
     * The last successful save response, retained even if a later wait was interrupted.
     */
    public SaveResponse lastCheckpoint() {
        return lastCheckpoint;
    }

    /**
     * The handle bound by {@code addAdapter} for {@code name}.
     */
    public TrainingHandle handle(String name) {
        if (name == null || name.isBlank()) {
            throw new TwinkleValidationException("adapterName must not be blank");
        }
        TrainingHandle handle = handles.get(name);
        if (handle == null) {
            throw new TwinkleValidationException(
                "No training handle for adapter '" + name + "'; call addAdapter first. Known: "
                    + handles.keySet());
        }
        return handle;
    }

    /**
     * Selects the adapter used by the no-handle convenience methods.
     */
    public ModelClient useAdapter(String name) {
        handle(name);
        adapterName = name;
        return this;
    }

    // ------------------------------------------------------------------ //
    // Adapter lifecycle
    // ------------------------------------------------------------------ //

    /**
     * Adds a LoRA adapter and returns its training handle.
     */
    public TrainingHandle addAdapter(String name, LoraConfig config) {
        return addAdapter(name, config, Map.of());
    }

    /**
     * Adds a LoRA adapter (or, with a null config, a full-parameter training)
     * and returns its training handle.
     *
     * <p>5.0 requires a {@code client_create_id} so the server can deduplicate a
     * retried create, and expects {@code config} as a serialized JSON string
     * containing {@code _TWINKLE_TYPE_} and an integer {@code r}.
     */
    public TrainingHandle addAdapter(String name, LoraConfig config, Map<String, ?> options) {
        requireName(name);
        synchronized (adapterLock) {
            ensureOpen();
            if (closing) {
                throw new TwinkleValidationException(
                    "ModelClient is closing and cannot create new trainings");
            }
            if (creating.contains(name)) {
                throw new TwinkleValidationException(
                    "A training with adapter '" + name + "' is already being created on this client");
            }
            if (handles.containsKey(name)) {
                throw new TwinkleValidationException(
                    "A training with adapter '" + name + "' already exists on this client; release it first");
            }
            creating.add(name);
        }
        try {
            ensureCreated();
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("client_create_id", UUID.randomUUID().toString());
            body.put("adapter_name", name);
            if (config != null) {
                body.put("config", config);
            }
            RequestBuilder.route(body, options, ADD_ADAPTER_FIELDS, "init_kwargs");
            JsonElement result = submitRaw("add_adapter_to_model", body);
            JsonObject value = JsonResults.object(result, "training handle");
            TrainingHandle handle = new TrainingHandle(
                JsonResults.requiredString(value, "training_id"), name);
            synchronized (adapterLock) {
                releases.add(new TrainingReleases.Release(
                    basePath + "/remove_adapter", name, handle.trainingId(),
                    () -> forget(name, handle.trainingId())));
                handles.put(name, handle);
                adapterName = name;
                creating.remove(name);
                adapterLock.notifyAll();
            }
            return handle;
        } catch (RuntimeException error) {
            synchronized (adapterLock) {
                creating.remove(name);
                adapterLock.notifyAll();
            }
            throw error;
        }
    }


    /**
     * Releases one client-owned adapter from the training component.
     */
    public void removeAdapter(String name) {
        ensureOpen();
        TrainingHandle handle = handle(name);
        releases.release(new TrainingReleases.Release(
            basePath + "/remove_adapter", name, handle.trainingId(),
            () -> forget(name, handle.trainingId())), transport, future, false);
    }
    /**
     * Releases every adapter created by this object.
     */
    public void close() {
        List<String> names;
        synchronized (adapterLock) {
            if (closed || closing) {
                return;
            }
            closing = true;
            long deadline = System.nanoTime() + CLOSE_WAIT.toNanos();
            while (!creating.isEmpty()) {
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0) {
                    break;
                }
                try {
                    adapterLock.wait(Math.max(1L, remaining / 1_000_000L));
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
            names = List.copyOf(handles.keySet());
        }
        List<TwinkleException> failures = new ArrayList<>();
        for (String name : names) {
            TrainingHandle handle = handles.get(name);
            if (handle == null) {
                continue;
            }
            try {
                releases.release(new TrainingReleases.Release(
                    basePath + "/remove_adapter", name, handle.trainingId(),
                    () -> forget(name, handle.trainingId())), transport, future, true);
            } catch (RuntimeException error) {
                failures.add(error instanceof TwinkleException twinkle
                    ? twinkle : new TwinkleException("Failed to release adapter " + name, error));
            }
        }
        synchronized (adapterLock) {
            closed = true;
        }
        if (!failures.isEmpty()) {
            TwinkleException first = failures.get(0);
            for (int index = 1; index < failures.size(); index++) {
                first.addSuppressed(failures.get(index));
            }
            throw first;
        }
    }

    /**
     * Stops the underlying training without requiring a live session.
     */
    public void stopTraining() {
        ensureOpen();
        TrainingHandle handle = current();
        submitFor(handle, "stop_training", new LinkedHashMap<>(), false);
        releases.discard(handle.trainingId());
        forget(handle.adapterName(), handle.trainingId());
    }

    // ------------------------------------------------------------------ //
    // Forward family
    // ------------------------------------------------------------------ //
     public JsonElement forward(JsonElement inputs) {
        return forward(inputs, Map.of());
    }

    public JsonElement forward(JsonElement inputs, Map<String, ?> options) {
        Map<String, Object> body = inputBody(inputs);
        RequestBuilder.route(body, options, FORWARD_FIELDS, "loss_kwargs");
        return JsonResults.inner(submit("forward", body, false));
    }

    public JsonElement forwardOnly(JsonElement inputs) {
        return forwardOnly(inputs, Map.of());
    }

    public JsonElement forwardOnly(JsonElement inputs, Map<String, ?> options) {
        Map<String, Object> body = inputBody(inputs);
        RequestBuilder.route(body, options, FORWARD_ONLY_FIELDS, "loss_kwargs");
        return JsonResults.inner(submit("forward_only", body, false));
    }

    public JsonElement forwardBackward(JsonElement inputs) {
        return forwardBackward(inputs, Map.of());
    }

    public JsonElement forwardBackward(JsonElement inputs, Map<String, ?> options) {
        Map<String, Object> body = inputBody(inputs);
        RequestBuilder.route(body, options, FORWARD_BACKWARD_FIELDS, "loss_kwargs");
        return JsonResults.inner(submit("forward_backward", body, true));
    }

    public void backward() {
        submit("backward", new LinkedHashMap<>(), true);
    }

    public double calculateLoss() {
        JsonElement result = JsonResults.inner(submit("calculate_loss", new LinkedHashMap<>(), false));
        if (result == null) {
            throw new TwinkleProtocolException("calculate_loss returned no value");
        }
        return result.getAsDouble();
    }

    public String trainConfigs() {
        JsonElement result = JsonResults.inner(submit("get_train_configs", new LinkedHashMap<>(), false));
        if (result == null) {
            throw new TwinkleProtocolException("get_train_configs returned no value");
        }
        return result.getAsString();
    }

    public JsonObject calculateMetric(boolean training) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("is_training", training);
        JsonElement result = JsonResults.inner(submit("calculate_metric", body, false));
        return JsonResults.object(result, "calculate_metric result");
    }

    // ------------------------------------------------------------------ //
    // Optimizer / scheduler
    // ------------------------------------------------------------------ //
    public void step() {
        step(Map.of());
    }

    public void step(Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        RequestBuilder.route(body, options, STEP_FIELDS, null);
        submit("step", body, true);
        completedStepCalls.incrementAndGet();
    }

    public void zeroGrad() {
        submit("zero_grad", new LinkedHashMap<>(), false);
    }

    public void lrStep() {
        lrStep(Map.of());
    }

    public void lrStep(Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        RequestBuilder.route(body, options, LR_STEP_FIELDS, null);
        submit("lr_step", body, true);
    }

    public String clipGradNorm(double maxGradNorm, int normType) {
        return clipGradNorm(maxGradNorm, normType, Map.of());
    }

    public String clipGradNorm(double maxGradNorm, int normType, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("max_grad_norm", maxGradNorm);
        body.put("norm_type", normType);
        RequestBuilder.route(body, options, GRAD_FIELDS, null);
        JsonElement result = JsonResults.inner(submit("clip_grad_norm", body, false));
        if (result == null) {
            throw new TwinkleProtocolException("clip_grad_norm returned no value");
        }
        return result.getAsString();
    }

    public void clipGradAndStep(double maxGradNorm, int normType) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("max_grad_norm", maxGradNorm);
        body.put("norm_type", normType);
        submit("clip_grad_and_step", body, true);
        completedStepCalls.incrementAndGet();
    }

    // ------------------------------------------------------------------ //
    // Plugin setters
    // ------------------------------------------------------------------ //

    public void setLoss(String lossClass) {
        setLoss(lossClass, Map.of());
    }
    public void setLoss(String lossClass, Map<String, ?> initKwargs) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("loss_cls", require(lossClass, "lossClass"));
        RequestBuilder.route(body, initKwargs, Set.of(), "init_kwargs");
        submit("set_loss", body, false);
    }

    public void setOptimizer(String optimizerClass, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("optimizer_cls", require(optimizerClass, "optimizerClass"));
        RequestBuilder.route(body, options, Set.of(), "init_kwargs");
        submit("set_optimizer", body, false);
    }

    public void setLrScheduler(String schedulerClass, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("scheduler_cls", require(schedulerClass, "schedulerClass"));
        RequestBuilder.route(body, options, Set.of(), "init_kwargs");
        submit("set_lr_scheduler", body, false);
    }

    /**
     * Sets the template. 5.0 removed the top-level {@code model_id}: the backend
     * always uses its own tokenizer id. Callers that really need to pass one can
     * put it in {@code options}, which becomes {@code init_kwargs}.
     */
    public void setTemplate(String templateClass, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("template_cls", require(templateClass, "templateClass"));
        RequestBuilder.route(body, options, Set.of(), "init_kwargs");
        submit("set_template", body, false);
    }

    public void setProcessor(String processorClass, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("processor_cls", require(processorClass, "processorClass"));
        RequestBuilder.route(body, options, Set.of(), "init_kwargs");
        submit("set_processor", body, false);
    }

    public void addMetric(String metricClass, Boolean training) {
        addMetric(metricClass, training, Map.of());
    }

    public void addMetric(String metricClass, Boolean training, Map<String, ?> initKwargs) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("metric_cls", require(metricClass, "metricClass"));
        if (training != null) {
            body.put("is_training", training);
        }
        RequestBuilder.route(body, initKwargs, Set.of(), "init_kwargs");
        submit("add_metric", body, false);
    }

    public void applyPatch(String patchClass) {
        applyPatch(patchClass, Map.of());
    }

    public void applyPatch(String patchClass, Map<String, ?> initKwargs) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("patch_cls", require(patchClass, "patchClass"));
        RequestBuilder.route(body, initKwargs, Set.of(), "init_kwargs");
        submit("apply_patch", body, false);
    }
     // ------------------------------------------------------------------ //
    // Checkpoint I/O
    // ------------------------------------------------------------------ //

    public SaveResponse save(String name, boolean saveOptimizer) {
        return save(name, saveOptimizer, Map.of());
    }

    public SaveResponse save(String name, boolean saveOptimizer, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("name", require(name, "name"));
        body.put("save_optimizer", saveOptimizer);
        RequestBuilder.route(body, options, SAVE_FIELDS, null);
        JsonElement result = submit("save", body, false);
        JsonObject value = JsonResults.object(result, "save result");
        SaveResponse response = new SaveResponse(
            JsonResults.requiredString(value, "twinkle_path"),
            JsonResults.string(value, "checkpoint_dir"));
        lastCheckpoint = response;
        return response;
    }

    public void load(String name, boolean loadOptimizer) {
        load(name, loadOptimizer, Map.of());
    }

    public void load(String name, boolean loadOptimizer, Map<String, ?> options) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("name", require(name, "name"));
        body.put("load_optimizer", loadOptimizer);
        RequestBuilder.route(body, options, LOAD_FIELDS, null);
        submit("load", body, false);
    }

    public JsonObject resumeFromCheckpoint(String name, boolean resumeOnlyModel) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("name", require(name, "name"));
        body.put("resume_only_model", resumeOnlyModel);
        JsonElement result = JsonResults.inner(submit("resume_from_checkpoint", body, false));
        return JsonResults.object(result, "resume_from_checkpoint result");
    }

    // ------------------------------------------------------------------ //
    // Request plumbing
    // ------------------------------------------------------------------ //
     private void ensureCreated() {
        if (created) {
            return;
        }
        synchronized (createLock) {
            if (created) {
                return;
            }
            JsonElement body = transport.post(basePath + "/create", Map.of("training_handles", true)).body();
            if (body == null || !body.isJsonObject()) {
                throw new TwinkleProtocolException("Server returned an invalid create response");
            }
            JsonObject value = body.getAsJsonObject();
            boolean supported = value.has("training_handles")
                && !value.get("training_handles").isJsonNull()
                && value.get("training_handles").getAsBoolean();
            if (!supported) {
                throw new TwinkleProtocolException(
                    "Server does not support training handles. Upgrade the Twinkle server to 5.0 "
                        + "and keep the Java client in sync.");
            }
            created = true;
        }
    }

    private TrainingHandle current() {
        String name = adapterName;
        if (name == null) {
            throw new TwinkleValidationException(
                "No adapter is bound; call addAdapter(...) or useAdapter(...) first");
        }
        return handle(name);
    }

    private Map<String, Object> inputBody(JsonElement inputs) {
        if (inputs == null) {
            throw new TwinkleValidationException("inputs must not be null");
        }
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("inputs", inputs);
        return body;
    }

    private JsonElement submit(String endpoint, Map<String, Object> values, boolean stateful) {
        ensureOpen();
        TrainingHandle handle = current();
        ensureCreated();
        return submitFor(handle, endpoint, values, stateful);
    }

    private JsonElement submitFor(TrainingHandle handle, String endpoint, Map<String, Object> values,
                                  boolean stateful) {
        Map<String, Object> body = new LinkedHashMap<>(values);
        body.put("training_id", handle.trainingId());
        body.put("adapter_name", handle.adapterName());
        if (stateful || SEQUENCED_ENDPOINTS.contains(endpoint)) {
            body.put("seq_id", nextSeq(handle.trainingId()));
        }
        return future.await(transport.post(basePath + "/" + endpoint, body));
    }

    private JsonElement submitRaw(String endpoint, Map<String, Object> body) {
        ensureOpen();
        return future.await(transport.post(basePath + "/" + endpoint, body));
    }

    private long nextSeq(String trainingId) {
        return sequences.computeIfAbsent(trainingId, key -> new AtomicLong()).incrementAndGet();
    }

    /**
     * A late response must never erase a newer same-name binding.
     */
    private void forget(String name, String trainingId) {
        synchronized (adapterLock) {
            TrainingHandle current = handles.get(name);
            if (current != null && current.trainingId().equals(trainingId)) {
                handles.remove(name);
                if (name.equals(adapterName)) {
                    adapterName = null;
                }
            }
        }
        releases.discard(trainingId);
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("ModelClient is closed");
        }
    }

    private static void requireName(String name) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("adapterName must not be blank");
        }
    }

    private static String stripScheme(String value) {
        int index = value.indexOf("://");
        return index >= 0 ? value.substring(index + 3) : value;
    }

    private static String encodeSegment(String value) {
        return java.net.URLEncoder.encode(value, java.nio.charset.StandardCharsets.UTF_8)
            .replace("+", "%20")
            .replace("%2F", "/");
    }

    private static String require(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        return value;
    }
}