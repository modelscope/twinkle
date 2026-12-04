# CosineWarmupScheduler

This LRScheduler warms up the learning rate at the start of training and decays it once the target learning rate is reached.

```python
class CosineWarmupScheduler:

    def __init__(self, optimizer, num_warmup_steps: int, num_training_steps: int, num_cycles: float = 0.5):
        ...

    ...
```

Constructor arguments:
- optimizer: the optimizer instance
- num_warmup_steps: number of warmup steps
- num_training_steps: total number of training steps
- num_cycles: number of cosine cycles. The default 0.5 is half a cosine period, i.e. decay from the maximum learning rate to the minimum. Set it to 1 to decay from the maximum to the minimum and back to the maximum.
- last_epoch: starting step, default -1 (start from scratch); pass it in when resuming training.

`set_lr_scheduler` also accepts any scheduler from `torch.optim.lr_scheduler` (e.g. `'CosineAnnealingLR'`), constructed by name or by class.

These arguments are set through the model's `set_lr_scheduler`:

```python
model.set_lr_scheduler(CosineWarmupScheduler, num_warmup_steps=10, num_training_steps=100, num_cycles=0.5)
```

The optimizer argument does not need to be passed; the model module adds it internally.

> Megatron models only support their own `OptimizerParamScheduler` (`set_lr_scheduler('OptimizerParamScheduler', ...)` or no argument). Passing any other scheduler raises `NotImplementedError`.
