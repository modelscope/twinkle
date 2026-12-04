# LinearWarmupScheduler

This LRScheduler warms up the learning rate at the start of training and decays it once the target learning rate is reached.

```python
class LinearWarmupScheduler:

    def __init__(self, optimizer, num_warmup_steps: int, num_training_steps: int):
        ...

    ...
```

Constructor arguments:
- optimizer: the optimizer instance
- num_warmup_steps: number of warmup steps
- num_training_steps: total number of training steps
- last_epoch: starting step, default -1 (start from scratch); pass it in when resuming training.

After warmup the learning rate decays linearly to 0. `set_lr_scheduler` also accepts any scheduler from `torch.optim.lr_scheduler` (e.g. `'CosineAnnealingLR'`), constructed by name or by class.

These arguments are set through the model's `set_lr_scheduler`:

```python
model.set_lr_scheduler(LinearWarmupScheduler, num_warmup_steps=10, num_training_steps=100)
```

The optimizer argument does not need to be passed; the model module adds it internally.

> Megatron models only support their own `OptimizerParamScheduler` (`set_lr_scheduler('OptimizerParamScheduler', ...)` or no argument). Passing any other scheduler raises `NotImplementedError`.
