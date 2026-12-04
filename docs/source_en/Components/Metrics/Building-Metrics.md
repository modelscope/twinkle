# Building Metrics

A metric (`twinkle.metric.Metric`) accumulates the data sent by the training loop at each optimizer step and aggregates it into a dict at the logging point. It is not a function: `accumulate` is called multiple times by forward, and `calculate` is called once by the logging point and returns the result, so a `reset` is needed to zero it out.

## Base class

```python
class Metric:

    def __init__(self, device_mesh, process_group, **kwargs):
        self.process_group = process_group
        self.device_mesh = device_mesh

    # Because of microbatches, the inputs passed to a Metric may be a List
    def accumulate(self, inputs: Union[InputFeature, List[InputFeature]], outputs, **kwargs): ...
    def calculate(self): ...
    def reset(self): ...

    def gather_results(self, local_results: List[Dict[str, Any]]):
        # all_gather across the DP group when both device_mesh and process_group are present; otherwise returned as-is
        ...
```

`gather_results` collects the local statistics of each DP rank onto every rank, and `calculate` computes global values over the aggregated list; when `device_mesh=None` it degrades to a single process. The dict returned by `calculate` is merged directly into the training log, with values formatted as strings (`'0.85'`, `'12.3%'`).

## Attaching to a model

```python
model.add_metric('GRPOMetric', is_training=True, epsilon=0.2)   # construct by name
model.add_metric(GRPOMetric, is_training=True, epsilon=0.2)      # or pass the class
```

| Argument | Meaning |
|---|---|
| `metric_cls` | a `Metric` subclass or its registered name; extra keyword arguments are passed to the constructor |
| `is_training` | `True` attaches only to the training state, `False` only to the evaluation state, `None` attaches a new instance to each |
| `adapter_name` | which optimizer group to attach to; defaults to the current group |
| `loss_key` | accumulate only after the forward of that loss; used for multi-loss training |

`TransformersModel` has `LossMetric`, `Accuracy` and `TrainMetric` built in by default, one each for the training and evaluation states; the `acc_strategy` argument of `TransformersModel` decides the `strategy` of `Accuracy`. `MegatronModel` only carries `LossMetric` and `TrainMetric`, because `Accuracy` does not yet accept `List[InputFeature]`. `remove_metric(metric_type, adapter_name=None)` deletes the instance of a class.

## Call chain

After the forward of each microbatch, `optimizer_group.accumulate_metrics` calls `accumulate(status.inputs, status.outputs, **metric_kwargs)` on every metric of that state. `metric_kwargs` is composed of two parts: the keyword arguments from forward passed through as-is (`old_logps`, `advantages`, `ref_outputs`, etc.), plus the training loop's state `lr`, `step`, `gradient_accumulation_steps`, `grad_norm`, `loss_reduction`. Each metric picks the keys it needs and swallows the rest via `**kwargs`.

The logging point calls `model.calculate_metric(is_training)`. It first calls `accumulate_metrics` to finish the last microbatch, then `torch.empty_cache()` to release the cache (the NCCL communicator used for aggregation allocates GPU memory outside the cache the first time it is created), then merges with `results.update(metric.calculate())` in attachment order. A later key with the same name overrides an earlier one, so a metric added later by the recipe can override a same-named key of a default metric (e.g. `train/n_trainable_tokens`).

`calculate_metric` clears `status.inputs / outputs` after aggregation, and each metric `reset`s itself.
