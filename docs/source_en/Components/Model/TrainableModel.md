# TrainableModel

`TrainableModel` (`twinkle.model.base`) is the base class of all training models in twinkle; the old name `TwinkleModel` is no longer used. A twinkle model contains not only the model itself but also the training components that go with it, and most of the components introduced in other documents are combined here.

Any model that conforms to the `TrainableModel` base class can be used with the other components of the framework. The abstract methods are grouped by the model lifecycle: computation, optimization, persistence, assembly, and resource management.

```python
from twinkle.model import TrainableModel

class TrainableModel(ABC):

    # -- Computation --
    @abstractmethod
    def forward(self, *, inputs: Dict[str, Any], **kwargs):
        # Run one forward pass and return logits
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def forward_only(self, *, inputs: Dict[str, Any], **kwargs):
        # Run one forward pass in inference mode and return logits
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def calculate_loss(self, **kwargs):
        # Compute the loss with a Loss subclass
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def backward(self, **kwargs):
        # Run one backward pass
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def forward_backward(self, *, inputs: Dict[str, Any], **kwargs):
        # Combines forward, loss computation, and backward, and returns the loss value
        # Supports the adapter_name argument to apply to a specific LoRA

    # -- Optimization --
    @abstractmethod
    def clip_grad_norm(self, max_grad_norm: float = 1.0, norm_type=2, **kwargs):
        # Gradient clipping; takes effect once gradient_accumulation_steps is reached, which can be passed in kwargs
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def step(self, **kwargs):
        # Gradient update; takes effect once gradient_accumulation_steps is reached, which can be passed in kwargs
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def zero_grad(self, **kwargs):
        # Gradient clearing; takes effect once gradient_accumulation_steps is reached, which can be passed in kwargs
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def lr_step(self, **kwargs):
        # Learning rate update; takes effect once gradient_accumulation_steps is reached, which can be passed in kwargs
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def clip_grad_and_step(self, max_grad_norm: float=1.0, norm_type=2, **kwargs):
        # Combines clip, step, zero_grad, and lr_step
        # Supports the adapter_name argument to apply to a specific LoRA

    # -- Persistence --
    @abstractmethod
    def save(self, name: str, output_dir: Optional[str] = None, **kwargs):
        # Save a checkpoint
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs):
        # Load a checkpoint
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def get_state_dict(self, **kwargs):
        # Get the state_dict
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def resume_from_checkpoint(self, checkpoint_dir: str, *, resume_only_model: bool = False, **kwargs):
        # Restore the training state; with resume_only_model=True, only the weights are loaded
        # Supports the adapter_name argument to apply to a specific LoRA

    # -- Assembly --
    @abstractmethod
    def set_loss(self, loss_cls: Union[Loss, Type[Loss], str, Callable[[InputFeature, ModelOutput, ...], torch.Tensor]], **kwargs):
        # Set the loss
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def set_optimizer(self, optimizer_cls: Union[Optimizer, Type[Optimizer], str], **kwargs):
        # Set the optimizer
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def set_lr_scheduler(self, scheduler_cls: Union[LRScheduler, Type[LRScheduler], str], **kwargs):
        # Set the lr_scheduler
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def apply_patch(self, patch_cls: Union[Patch, Type[Patch], str], **kwargs):
        # Apply a patch to the model

    @abstractmethod
    def add_metric(self, metric_cls: Union[Metric, str], is_training: Optional[bool] = None, **kwargs):
        # Add a metric; is_training specifies whether it accumulates in forward or forward_only. If not passed, it takes effect separately in both
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def calculate_metric(self, is_training: bool, **kwargs):
        # Compute the metrics and return them
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def add_adapter_to_model(self, adapter_name: str, config_or_dir, **kwargs):
        # Add a LoRA

    @abstractmethod
    def set_template(self, template_cls: Union[Template, Type[Template], str], **kwargs):
        # Set the template
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def set_processor(self, processor_cls: Union[InputProcessor, Type[InputProcessor], str], **kwargs):
        # Set the task data processing
        # Supports the adapter_name argument to apply to a specific LoRA

    @abstractmethod
    def get_train_configs(self, **kwargs) -> str:
        # Get the model training configuration, used for printing
        # Supports the adapter_name argument to apply to a specific LoRA

    # -- Resource management --
    @abstractmethod
    def empty_cache(self, **kwargs) -> None:
        # Release cached GPU memory
```

Resource lifecycle methods such as `offload_to_cpu` / `reload_to_gpu` / `upload_to_hub` are already implemented in the base class and are not abstract. Streaming weights to a sampler or a reference model (`send_weights` and the like) belongs to `CheckpointEngineMixin`, not to this base class: that is a transport protocol, not a model interface.
