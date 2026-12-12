package io.github.modelscope.twinkle;

import com.google.gson.JsonElement;
import io.github.modelscope.twinkle.model.ModelClient;
import io.github.modelscope.twinkle.processor.DataLoaderClient;
import io.github.modelscope.twinkle.processor.DatasetClient;
import io.github.modelscope.twinkle.runs.TrainingRunsClient;
import io.github.modelscope.twinkle.types.CapacityInfo;
import io.github.modelscope.twinkle.types.DatasetKind;
import io.github.modelscope.twinkle.types.DatasetMeta;
import io.github.modelscope.twinkle.types.LoraConfig;
import io.github.modelscope.twinkle.types.SaveResponse;
import io.github.modelscope.twinkle.types.ServerCapabilities;

import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Runnable end-to-end LoRA example for a 5.0 server.
 *
 * <p>All parameters come from environment variables; do not put tokens, private
 * addresses or local data paths in source control.
 */
public final class SelfCognitionTest {

    private static final Logger LOGGER = Logger.getLogger(SelfCognitionTest.class.getName());

    private SelfCognitionTest() {}

    /**
     * Starts one end-to-end remote LoRA training run.
     */
 public static void main(String[] args) {
        // Step 1: Configure the server, model, dataset, and training hyperparameters.
        String baseUrl = "*********";
        String token = "*********";
        String modelId = "Qwen3.5-0.8B";
        String serverTokenizerId = "*********";
        String datasetId = "*********";
        String template = "Qwen3_5Template";
        int batchSize = Integer.parseInt("4");
        int epochs = Integer.parseInt("1");
        double learningRate = Double.parseDouble("0.0001");

        // Step 2: Create the client and verify that the Twinkle server is available.
        try (TwinkleClient client = TwinkleClient.builder().baseUrl(baseUrl).apiKey(token).build()) {
            if (!client.healthCheck()) {
                throw new IllegalStateException("Twinkle health check failed");
            }

            ServerCapabilities capabilities = client.serverCapabilities();
            LOGGER.log(Level.INFO, "supported models:");
            capabilities.supportedModels().forEach(model -> LOGGER.log(Level.INFO, "- " + model.modelName()));
            LOGGER.log(Level.INFO, "task_envelope=" + capabilities.features().taskEnvelope()
                + ", cancel=" + capabilities.features().cancel());

            CapacityInfo capacity = client.capacityInfo();
            LOGGER.log(Level.INFO, "LoRA capacity: total={0}, used={1}, free={2}", new Object[]{capacity.maxLoras(), capacity.usedLoras(),
                capacity.freeLoras()});
            TrainingRunsClient.Page existingRuns = client.trainingRuns().list(10, 0);
            LOGGER.log(Level.INFO, "visible training runs: {0}", existingRuns.cursor().totalCount());
            // Step 3: Load, format, and encode the self-cognition dataset on the server.
            DatasetClient dataset = client.processors().dataset(
                DatasetKind.DATASET,Map.of("dataset_meta", DatasetMeta.of(datasetId)));
            dataset.setTemplate(template, Map.of("model_id", serverTokenizerId,"max_length", 512));
            dataset.map(
                "SelfCognitionProcessor",
                DatasetMeta.of(datasetId),
                Map.of("model_name", "twinkle模型", "model_author", "ModelScope社区"),
                Map.of());
            dataset.encode(false, Map.of("batched", true));
            // Step 4: Create a data loader and configure the model, LoRA adapter, and optimizer.
            DataLoaderClient dataLoader = client.processors().dataLoader(
                dataset.processorId(), Map.of("batch_size", batchSize));
            try (ModelClient model = client.models().open(modelId)) {
                model.addAdapter("default",new LoraConfig(8, 16, "all-linear", 0.01, "none", null),Map.of("gradient_accumulation_steps", 1));
                model.setTemplate(template, Map.of());
                model.setProcessor("InputProcessor", Map.of("padding_side", "right"));
                model.setLoss("CrossEntropyLoss");
                model.setOptimizer("Adam", Map.of("lr", learningRate));
                // Step 5: Run forward/backward passes and apply optimizer steps for each batch.
                for (int epoch = 0; epoch < epochs; epoch++) {
                    int step = 0;
                    for (JsonElement batch : dataLoader) {
                        model.forwardBackward(batch);
                        model.clipGradAndStep(1.0, 2);
                        if (step % 10 == 0) {
                            LOGGER.log(Level.INFO, "epoch {0}, step {1}, metrics: {2}",
                                new Object[]{epoch + 1, step, model.calculateMetric(true)});
                        }
                        step++;
                    }
                    LOGGER.log(Level.INFO, "epoch {0} finished, steps {1}", new Object[]{epoch + 1, step});
                }
                // Step 6: Save the final checkpoint on the server.
                SaveResponse saved = model.save("twinkle-java-final", true);
                LOGGER.log(Level.INFO, "checkpoint twinkle path:{0} " , saved.twinklePath());
                if (saved.checkpointDir() != null) {
                    LOGGER.log(Level.INFO, "checkpoint local dir: {0}" , saved.checkpointDir());
                }
            }
        }
    }

}
