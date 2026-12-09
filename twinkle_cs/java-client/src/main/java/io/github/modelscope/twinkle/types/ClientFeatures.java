package io.github.modelscope.twinkle.types;

/**
 * Optional client features advertised by the server.
 *
 * @param taskEnvelope whether the server uses the 5.0 task-envelope protocol
 * @param cancel whether the server can cancel a task that has not started
 * @param dataPlane whether the TransferQueue data plane is deployed
 * @param fullTraining whether full-parameter training is allowed
 * @param batchRetrieve reserved; whether batch retrieval is supported
 */
public record ClientFeatures(
        boolean taskEnvelope,
        boolean cancel,
        boolean dataPlane,
        boolean fullTraining,
        boolean batchRetrieve) {

    /** Defaults for an older server that sends no {@code features} block. */
    public static ClientFeatures defaults() {
        return new ClientFeatures(true, false, false, false, false);
    }
}
