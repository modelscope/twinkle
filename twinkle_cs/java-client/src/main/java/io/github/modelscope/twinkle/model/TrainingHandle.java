package io.github.modelscope.twinkle.model;

/**
 * A server-side training handle created by {@code add_adapter_to_model}.
 *
 * <p>5.0 replaces the adapter name as the operation key with an opaque training
 * id. Every training request must carry it together with the adapter name; the
 * handle keeps both so callers never have to remember them separately.
 *
 * @param trainingId  server-side training id
 * @param adapterName adapter label bound to that training
 */
public record TrainingHandle(String trainingId, String adapterName) {

    public TrainingHandle {
        if (trainingId == null || trainingId.isBlank()) {
            throw new IllegalArgumentException("trainingId must not be blank");
        }
        if (adapterName == null || adapterName.isBlank()) {
            throw new IllegalArgumentException("adapterName must not be blank");
        }
    }
}
