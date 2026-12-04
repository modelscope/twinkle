# Copyright (c) ModelScope Contributors. All rights reserved.
"""Train embedding, ranking and classification adapters on one Twinkle model."""

import argparse
import os
import uuid
from contextlib import ExitStack
from datetime import UTC, datetime

import json
import numpy as np
from twinkle_client import init_twinkle_client
from twinkle_client.exceptions import TaskFailedError

from twinkle.hub import HubOperation

EXAMPLES = (
    ("cat animal", "cat pet", "plane sky"),
    ("dog animal", "dog pet", "stock market"),
    ("apple fruit", "apple sweet", "car engine"),
    ("boat vehicle", "boat water", "banana fruit"),
)
CLASSES = ("animal", "fruit", "vehicle")
TASKS = {
    "embedding": ("InfonceLoss", {"temperature": 0.1, "use_batch": True}),
    "reranker": ("PointwiseRerankerLoss", {}),
    "seq_cls": ("SeqClsLoss", {"problem_type": "single_label_classification", "num_labels": len(CLASSES)}),
}


def report(**event):
    print(json.dumps({"time": datetime.now(UTC).isoformat(), **event}), flush=True)  # noqa: T201


def build_batches(tokenizer):
    def encode(text, label):
        ids = tokenizer.encode(text, truncation=True, max_length=128)
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "position_ids": list(range(len(ids))),
            "labels": ids if label is None else [label],
        }

    return {
        "embedding": [encode(text, int(index == 0)) for triplet in EXAMPLES for index, text in enumerate(triplet)],
        "reranker": [
            encode(f"Query: {query}\nDocument: {doc}", label)
            for query, positive, negative in EXAMPLES
            for doc, label in ((positive, 1), (negative, 0))
        ],
        "seq_cls": [encode(text, CLASSES.index(text.split()[-1])) for text, _, _ in EXAMPLES] * 2,
        "causal_lm": [encode(f"{query} matches {positive}.", None) for query, positive, _ in EXAMPLES] * 2,
    }


def add_adapter(client, stack, args, name, task):
    model = client.model(args.model)
    stack.callback(model.close)
    # Only the classification adapter fixes a label count. The reranker uses one score.
    options = {} if task == "causal_lm" else {"task": task}
    if task == "seq_cls":
        options["num_labels"] = len(CLASSES)
    run_id = model.add_adapter_to_model(
        name, {"target_modules": [args.target_module], "r": 4, "lora_alpha": 8}, **options
    )
    return model, run_id


def configure(model, task):
    model.set_template("Template", max_length=128)
    model.set_processor("InputProcessor", padding_side="right")
    loss, options = TASKS.get(task, ("CrossEntropyLoss", {}))
    model.set_loss(loss, **options)
    model.set_optimizer("Adam", lr=1e-3)


def read(model, task, batch, micro_batch_size, hidden_size):
    batching = {} if micro_batch_size is None else {"micro_batch_size": micro_batch_size}
    result = model.forward_only(inputs=batch, task=task, compute_loss=False, return_logits=True, **batching).result
    key = "embeddings" if task == "embedding" else "logits"
    expected = {"embedding": hidden_size, "reranker": 1, "seq_cls": len(CLASSES)}
    value = np.asarray(result[key], dtype=np.float32)
    if value.shape != (len(batch), expected[task]) or not np.isfinite(value).all():
        raise ValueError(f"{task} returned invalid {key} with shape {value.shape}")
    return value


def step(model, task, batch, micro_batch_size):
    options = {} if task == "causal_lm" else {"task": task}
    if micro_batch_size is not None:
        options["micro_batch_size"] = micro_batch_size
    model.forward_backward(inputs=batch, **options)
    model.clip_grad_and_step()
    loss = float(model.calculate_metric(is_training=True).result["loss"])
    if not np.isfinite(loss):
        raise ValueError(f"{task} returned a non-finite loss")
    return loss


def verify_capacity(client, args, label):
    with ExitStack() as stack:
        try:
            add_adapter(client, stack, args, f"{label}-overflow", "seq_cls")
        except TaskFailedError as exc:
            if exc.error_code != 409 or "Training replica limit reached" not in str(exc):
                raise
            report(check="fourth_adapter_rejected", request_id=exc.request_id)
            return
        raise RuntimeError("Trainer admitted a fourth adapter")


def run(args, batches, hidden_size):
    label = f"shared-tasks-{uuid.uuid4().hex[:10]}"
    # Keep each embedding triplet on one DP rank and put at least two groups in each microbatch.
    micro_batch_size = {task: len(batch) // args.dp_size if args.dp_size else None for task, batch in batches.items()}

    def outputs(task, model):
        return read(model, task, batches[task], micro_batch_size[task], hidden_size)

    with ExitStack() as stack:
        client = init_twinkle_client()
        stack.callback(client.close)
        sessions = {}
        for task in TASKS:
            model, run_id = add_adapter(client, stack, args, f"{label}-{task}", task)
            configure(model, task)
            sessions[task] = (model, run_id)
        run_ids = {task: run_id for task, (_, run_id) in sessions.items()}
        report(check="three_adapters_resident", model=args.model, run_ids=run_ids)

        previous = {task: outputs(task, model) for task, (model, _) in sessions.items()}
        for active, (model, _) in sessions.items():
            loss = step(model, active, batches[active], micro_batch_size[active])
            for task, (other, _) in sessions.items():
                value = outputs(task, other)
                if task == active:
                    if not np.any(np.abs(previous[task] - value) > 1e-6):
                        raise RuntimeError(f"{task} output did not change after the optimizer step")
                    report(check="optimizer_step", task=task, shape=value.shape, loss=loss)
                else:
                    np.testing.assert_allclose(value, previous[task], rtol=1e-4, atol=1e-5, err_msg=f"{task} isolation")
                previous[task] = value

        if args.verify:
            probe = init_twinkle_client(api_key=os.environ["TWINKLE_CAPACITY_PROBE_TOKEN"])
            stack.callback(probe.close)
            verify_capacity(probe, args, label)

            classifier, run_id = sessions["seq_cls"]
            saved = classifier.save(label, save_optimizer=True, consumed_train_samples=len(batches["seq_cls"]))
            stack.callback(client.delete_checkpoint, run_id, f"weights/{label}", missing_ok=True)
            classifier.remove_adapter()
            restored, _ = add_adapter(client, stack, args, f"{label}-restored", "seq_cls")
            configure(restored, "seq_cls")
            restored.resume_from_checkpoint(saved.twinkle_path)
            np.testing.assert_allclose(outputs("seq_cls", restored), previous["seq_cls"], rtol=1e-4, atol=1e-5)
            report(check="classification_checkpoint_restored")
            restored.remove_adapter()

            causal, _ = add_adapter(client, stack, args, f"{label}-causal", "causal_lm")
            configure(causal, "causal_lm")
            loss = step(causal, "causal_lm", batches["causal_lm"], micro_batch_size["causal_lm"])
            report(check="legacy_causal_lm", loss=loss)


def main():
    from transformers import AutoConfig, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Model name exposed by the server")
    parser.add_argument("--snapshot", help="Local copy of the model snapshot loaded by the server")
    parser.add_argument("--dp-size", type=int, choices=(1, 2), help="Megatron data-parallel size")
    parser.add_argument("--target-module", default="linear_qkv")
    parser.add_argument("--verify", action="store_true", help="Also check capacity, checkpoint restore and causal LM")
    parser.add_argument("--server-sha", help="Running server Git SHA recorded from the release metadata")
    parser.add_argument("--model-revision", help="Checkpoint revision recorded from the deployment")
    args = parser.parse_args()
    if args.verify:
        token = os.environ.get("TWINKLE_SERVER_TOKEN")
        probe = os.environ.get("TWINKLE_CAPACITY_PROBE_TOKEN")
        if not all((token, probe, args.snapshot, args.server_sha, args.model_revision)) or token == probe:
            parser.error("--verify requires two distinct tokens, --snapshot, --server-sha and --model-revision")
    snapshot = args.snapshot or HubOperation.download_model(f"ms://{args.model}")
    config = AutoConfig.from_pretrained(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    report(model=args.model, server_sha=args.server_sha, model_revision=args.model_revision, dp_size=args.dp_size)
    run(args, build_batches(tokenizer), config.get_text_config().hidden_size)
    report(check="passed", model=args.model)


if __name__ == "__main__":
    main()
