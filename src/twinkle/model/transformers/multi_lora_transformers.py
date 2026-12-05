# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import torch.distributed as dist
import transformers
from contextlib import contextmanager
from copy import deepcopy
from peft import LoraConfig, PeftConfig, PeftModel, load_peft_weights
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from typing import Any, Callable, Dict, List, Literal, Optional, Type, Union

from twinkle import DeviceMesh, remote_class, remote_function, template, torch_util
from twinkle.data_format import InputFeature, Trajectory
from twinkle.hub import HubOperation
from twinkle.loss import Loss
from twinkle.metric import Metric
from twinkle.processor import InputProcessor
from twinkle.utils import get_logger
from ..base import ModelLoaderProtocol
from ..multi_lora import MultiLora, MultiLoraTaskHeadSlots
from ..tasks import get_task_spec_obj
from .transformers import CHECKPOINT_ADAPTER_NAME, OptimizerGroup, TransformersModel, \
    _default_adapter_name

logger = get_logger()


@remote_class()
class MultiLoraTransformersModel(TransformersModel, PreTrainedModel):
    # Class-level defaults: a subclass that overrides __init__ wholesale (ms-swift's sentence-
    # transformer host builds its own state without super()) still reads as a slot-less host
    # instead of hitting AttributeError on the head-slot machinery. Inherited from
    # TrainableModel -- see the attached-head lifecycle there.

    def __init__(
            self,  # noqa
            model_cls=None,
            model_id: Optional[str] = None,
            config: Optional[PretrainedConfig] = None,
            device_mesh: Optional[DeviceMesh] = None,
            mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
            strategy: Literal['accelerate', 'native_fsdp'] = 'accelerate',
            ddp_config: Dict[str, Any] = None,
            fsdp_config: Dict[str, Any] = None,
            lora_config: Dict[str, Any] = None,
            grad_scaler_config: Dict[str, Any] = None,
            memory_efficient_init: bool = False,
            max_loras: int = 5,
            max_r: int = 32,
            max_length: int = 8192,
            target_modules: Union[List[str], str] = 'all-linear',
            task: Optional[str] = None,
            task_head_loader: Optional[tuple] = None,
            num_labels: Optional[int] = None,
            max_num_labels: int = 100,
            model_loader: Optional[ModelLoaderProtocol] = None,
            gradient_checkpointing: bool = True,
            gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
            acc_strategy: str = 'token',
            model_arch: Optional[Dict[str, Any]] = None,
            kernels: Optional[List[str]] = None,
            **kwargs):
        new_special_tokens = kwargs.pop('new_special_tokens', None)
        if new_special_tokens:
            # Tenants share one frozen base tokenizer/embedding, so the vocab cannot be grown here;
            # pre-grow the tokenizer or use the single-tenant TransformersModel.
            raise ValueError('new_special_tokens is not supported on the multi-LoRA model.')
        os.environ['TOKENIZERS_PARALLELISM'] = 'true'
        self._try_init_process_group()
        super(PreTrainedModel, self).__init__()
        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self._fsdp_config = dict(fsdp_config or {})
        if self._fsdp_config.get('reshard_after_forward', True) is not True:
            raise ValueError('Multi-LoRA FSDP requires reshard_after_forward=True for safe adapter switching.')
        self._ddp_config = dict(ddp_config or {})
        if self._ddp_config.get('find_unused_parameters') is False or self._ddp_config.get('static_graph', False):
            raise ValueError('Multi-LoRA DDP requires find_unused_parameters=True and static_graph=False.')
        self._ddp_config.setdefault('find_unused_parameters', True)
        self._memory_efficient_init = memory_efficient_init
        self._router_replay_enabled = bool(kwargs.pop('enable_router_replay', False))
        self._router_replay_applied = False
        # ``_acc_strategy`` and ``model_arch`` are read by inherited ``TransformersModel`` code -- the
        # former by ``_construct_default_optimizer_group`` (reached from ``_register_adapter``, i.e. every
        # ``add_adapter_to_model``) and the latter by the Muon/GaLore param-group builder and the
        # multimodal ``'all-linear'`` expansion. This fork overrides ``__init__`` wholesale instead of
        # forwarding kwargs to ``super().__init__()``, so it has to set both itself; ``model_arch`` gets the
        # same role normalization the base applies.
        self._acc_strategy = acc_strategy
        self.model_arch = dict(model_arch or {})
        for _role in ('language_model', 'vision_tower', 'aligner'):
            _value = self.model_arch.get(_role)
            self.model_arch[_role] = [_value] if isinstance(_value, str) else list(_value or [])
        self._decide_strategy(strategy)
        self.grad_scaler_config = grad_scaler_config
        self.lora_config = lora_config
        if model_id is not None:
            model_id = HubOperation.download_model(model_id)
        self.model_id = model_id
        self._model_loader = model_loader
        self._default_tokenizer = None
        if config is not None:
            self.hf_config = config
        elif model_loader is not None and model_id is not None:
            # Caller-supplied loader (see ModelLoaderProtocol) owns construction -- the same seam
            # TransformersModel uses, so a family that rewrites config/processor/model keeps doing so
            # under multi-LoRA too instead of falling back to the transformers-namespace default.
            self.hf_config = model_loader.process_config(model_loader.build_config(model_id))
        else:
            from transformers import AutoConfig
            self.hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        if model_loader is None or model_id is None:
            if model_cls is None and getattr(self.hf_config, 'architectures', None):
                model_cls = self.hf_config.architectures[0]
            if model_cls is None:
                model_cls = AutoModelForCausalLM
            if isinstance(model_cls, str):
                model_cls = getattr(transformers, model_cls)
        if model_loader is not None and model_id is not None:
            processor = model_loader.process_tokenizer(model_loader.build_processor(model_id, self.hf_config))
            self._default_tokenizer = processor
            load_kwargs = {**kwargs, **self.strategy.init_kwargs()}
            with self.strategy.pretrained_load_context():
                model = model_loader.build_model(model_id, config=self.hf_config, processor=processor, **load_kwargs)
            self.model = model_loader.process_model(model)
        elif model_id is None:
            self.model = model_cls.from_config(self.hf_config, **kwargs)
        elif self._should_init_empty_pretrained_model_on_this_rank():
            self.model = self._init_empty_model_from_config(model_cls, **kwargs)
        else:
            # Trigger transformers' FSDP-aware loading: meta-device init + rank-0-only weight load.
            with self.strategy.pretrained_load_context():
                self.model = model_cls.from_pretrained(model_id, config=self.hf_config, **kwargs)
        # ``from_pretrained``/``from_config`` may deepcopy the supplied config before applying runtime
        # overrides such as ``attn_implementation``. Keep Twinkle's config reference aligned with the
        # config the model actually uses -- the SAME sync the single-tenant TransformersModel does. This
        # fork overrides ``__init__`` wholesale and previously omitted it, so ``self.hf_config`` stayed
        # the fresh pre-load config (``_attn_implementation=None``) while the loaded model ran FA2. The
        # packed/padding-free processor guard reads ``hf_config._attn_implementation`` and therefore
        # refused every remote packed value forward even on a FA2 host (G43 B4).
        self.hf_config = self.model.config
        # pop: tokenizer_id is not a from_pretrained argument, so it must not leak into the model
        # construction kwargs above.
        self.tokenizer_id = kwargs.pop('tokenizer_id', self.model_id)
        self._model_wrapped = False
        self.sp_strategy = None
        # Initialize expert parallel attributes (required by set_optimizer in TransformersModel)
        self.optimizer_group: Dict[str, OptimizerGroup] = {}
        self.multi_adapter = MultiLora(max_loras=max_loras, max_r=max_r, max_length=max_length)
        if kernels:
            from twinkle.kernel import kernelize, select_kernel_ops
            kernelize(self.model, select_kernel_ops(kernels))
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False, **(gradient_checkpointing_kwargs or {})})
        self.model = self.multi_adapter.patch(self.model, target_modules=target_modules, lora_config=self.lora_config)
        # PEFT creates LoRA parameters in FP32 even when the base model uses a
        # lower-precision dtype. Align the preallocated slots before FSDP2
        # records their parameter and gradient dtypes.
        self._ensure_lora_dtype(self.model)
        # Head slots -- the same pre-allocation the megatron multi-LoRA host does: one slot
        # module per LoRA slot on the (still unwrapped) model, so every slot's parameters
        # enter the DDP/FSDP wrap (the lazy wrap below fires on the first forward / optimizer
        # setup, and a tenant added AFTER that could never join the reducer). Every slot carries
        # the standard classifier at the deployment's label capacity; a deployment whose model
        # loader names a family head adds that family head too. ``task`` / ``num_labels`` only
        # DEFAULT a tenant that names none; the host itself serves every tenant whose head it
        # pre-allocated (see ``MultiLoraTaskHeadSlots``).
        self._default_head_task = task or ('decision' if task_head_loader is not None else None)
        self._default_num_labels = num_labels
        self.max_num_labels = max_num_labels
        self.task_head_slots = MultiLoraTaskHeadSlots(
            max_loras, max_num_labels=max_num_labels, decision_loader=task_head_loader)
        self._build_task_head_slots()
        self.multi_adapter.save_initial_weights()
        # Active group for compatibility with single adapter
        self.active_group = None
        self.handler = self.register_global_mm_forward_hook()
        self.multi_adapter.reset_adapter_status()

    def _check_adapter_valid(self, adapter_name: str):
        assert adapter_name and adapter_name in self.optimizer_group, (f'Use a valid adapter_name first, '
                                                                       f'current is: {adapter_name}')

    def register_global_mm_forward_hook(self):

        def forward_hook(model, args, kwargs):
            active_adapter = model.active_adapters[0]
            active_adapter = self.multi_adapter.find_lora(active_adapter).tenant_adapter_name
            optimizer_group = self.optimizer_group[active_adapter]
            template = optimizer_group.template
            assert template is not None
            return template.pre_forward_hook(model, args, kwargs)

        model = self.strategy.unwrap_model(self.model)
        return model.register_forward_pre_hook(forward_hook, with_kwargs=True)

    def register_mm_forward_hook(self, optimizer_group: OptimizerGroup):
        pass

    def unregister_mm_forward_hook(self, optimizer_group: OptimizerGroup):
        pass

    def _lazy_wrap_model(self):
        if self._model_wrapped:
            return
        # PEFT freezes inactive slots. DDP must nevertheless register all slots,
        # since a later tenant may activate any of them on this resident model.
        with self.multi_adapter.trainable_slots():
            super()._lazy_wrap_model()
            # Reset must restore the synchronized (and possibly sharded) basis,
            # not the rank-local initialization captured before model wrapping.
            self.multi_adapter.save_initial_weights()
            if self.task_head_slots is not None:
                self.task_head_slots.refresh_initial_weights(self._task_head_host(), self.multi_adapter._read_param_tensor)

    def _build_task_head_slots(self) -> None:
        """Pre-allocate the head slots on the unwrapped model (see ``MultiLoraTaskHeadSlots``).

        Building and its validation live on the shared TrainableModel lifecycle
        (``_build_task_head``); only the transformers placement (align to the host's
        device/dtype policy) is backend-specific and stays here."""
        standard = get_task_spec_obj(MultiLoraTaskHeadSlots.STANDARD_HEAD)
        loader = self.task_head_slots.decision_loader
        builders = {MultiLoraTaskHeadSlots.STANDARD_HEAD: lambda: standard.align_head(
            self._task_head_host(), standard.build_head(self.hf_config, self.max_num_labels))}
        if loader is not None:
            decision = get_task_spec_obj(MultiLoraTaskHeadSlots.DECISION_HEAD)
            builders[MultiLoraTaskHeadSlots.DECISION_HEAD] = lambda: decision.align_head(
                self._task_head_host(),
                self._build_task_head('decision', loader, None))
        self.task_head_slots.build(self._task_head_host(), builders)

    def _bind_task_head_slot(self, adapter_name: str, task: str, num_labels: Optional[int],
                             task_head_loader: Optional[tuple]) -> None:
        """Bind the lowest free head slot to a tenant of ``task`` (see ``MultiLoraTaskHeadSlots.bind``)."""
        self.task_head_slots.bind(adapter_name, self._task_head_host(), task, num_labels=num_labels,
                                  task_head_loader=task_head_loader)

    def _release_task_head_slot(self, adapter_name: str) -> None:
        """Unbind a tenant's head slot and restore its build-time weights in place.
        A subclass that overrides ``__init__`` wholesale (the sentence-transformer host) carries
        no slot pool and releases nothing."""
        if self.task_head_slots is not None:
            self.task_head_slots.release(adapter_name, self._task_head_host(),
                                         self.multi_adapter._write_param_tensor)

    def _maybe_apply_expert_parallel(self):
        if self._memory_efficient_init:
            raise NotImplementedError('Expert parallel is not supported with memory_efficient_init')
        return super()._maybe_apply_expert_parallel()

    def _ensure_target_parameter_lora_installed(self, config: LoraConfig) -> None:
        target_parameters = getattr(config, 'target_parameters', None)
        if not target_parameters:
            return
        if self._model_wrapped:
            raise RuntimeError('target_parameters LoRA must be installed before FSDP/DDP wrapping')
        if getattr(self, '_enable_expert_parallel', False):
            self.strategy.capture_pre_ep_state_if_needed(self.model, enable_ep=True)
            # Do not shard the MoE layers here: sharding must wait until the rank0 weight broadcast
            # during wrap_model -- ranks without materialized weights cannot be sharded yet.
        self.multi_adapter.patch_target_parameters(self.model, target_parameters)

    @contextmanager
    def _adapter_context(self, adapter_name: str, disable_lora: bool = False):
        """Activate a tenant while keeping FSDP2's trainable parameter set stable.

        The mask is restored inside ``MultiLora`` right after the PEFT calls that rewrite
        requires_grad (``set_adapter`` / ``enable_adapter_layers`` / ``disable_adapter_layers``),
        so the steady state of one tenant costs no module-tree walk per micro-batch."""
        with self.multi_adapter.adapter(adapter_name, disable_lora=disable_lora) as slot_name:
            yield slot_name

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward(self, *, inputs: Union[InputFeature, List[InputFeature], Trajectory, List[Trajectory]], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        optimizer_config = self.optimizer_group[kwargs.get('adapter_name')]
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (isinstance(inputs, list)
                                                                        and self._not_encoded(inputs[0])):
            # Trajectory or List[Trajectory]
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        self.multi_adapter.check_length(inputs)
        with self._adapter_context(kwargs.get('adapter_name')):
            return super().forward(inputs=inputs, **kwargs)

    @remote_function(dispatch='slice_dp', collect='tensor_dict')
    def forward_only(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        adapter_name = kwargs.get('adapter_name')
        disable_lora = kwargs.get('disable_lora', False)
        self._check_adapter_valid(adapter_name)
        optimizer_config = self.optimizer_group[adapter_name]
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (isinstance(inputs, list)
                                                                        and self._not_encoded(inputs[0])):
            # Trajectory or List[Trajectory]
            assert optimizer_config.template is not None, \
                'Use set_template to add a template when trying to input `List[Trajectory]`'
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        self.multi_adapter.check_length(inputs)
        with self._adapter_context(adapter_name, disable_lora=disable_lora):
            return super().forward_only(inputs=inputs, **kwargs)

    @remote_function(dispatch='slice_dp', collect='mean')
    def calculate_loss(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            return super().calculate_loss(**kwargs)

    @remote_function()
    def backward(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().backward(**kwargs)

    @remote_function()
    def clip_grad_norm(self, max_grad_norm: float = 1.0, norm_type=2, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            return super().clip_grad_norm(max_grad_norm, norm_type=norm_type, **kwargs)

    @remote_function()
    def step(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().step(**kwargs)

    @remote_function()
    def zero_grad(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().zero_grad(**kwargs)

    @remote_function()
    def lr_step(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().lr_step(**kwargs)

    @remote_function(dispatch='all')
    def set_loss(self, loss_cls: Union[Type[Loss], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_loss(loss_cls, **kwargs)

    @remote_function(dispatch='all')
    def set_optimizer(self, optimizer_cls: Union[Type[Optimizer], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        with self._adapter_context(kwargs.get('adapter_name')):
            super().set_optimizer(optimizer_cls, **kwargs)

    @remote_function()
    def add_adapter_to_model(self, adapter_name: str, config_or_dir: Union[PeftConfig, str], **kwargs):
        adapter_mode = kwargs.pop('adapter_mode', 'lora')
        if adapter_mode != 'lora':
            raise ValueError(f'MultiLoraTransformersModel only supports LoRA adapters, got {adapter_mode!r}.')
        config = self._copy_lora_config(config_or_dir)
        if config.modules_to_save:
            raise ValueError('modules_to_save is not supported for a multi-tenant LoRA adapter.')
        self._expand_multimodal_lora_target(
            config,
            self.strategy.unwrap_model(self.model),
            freeze_llm=kwargs.pop('freeze_llm', False),
            freeze_vit=kwargs.pop('freeze_vit', True),
            freeze_aligner=kwargs.pop('freeze_aligner', True))
        self.multi_adapter.validate_tenant_target_modules(config.target_modules,
                                                          getattr(config, 'target_parameters', None))
        self._register_adapter(adapter_name, config, **kwargs)

    @staticmethod
    def _copy_lora_config(config_or_dir: Union[PeftConfig, str]) -> LoraConfig:
        """Validate and copy a client-provided LoRA config before normalizing it."""
        if isinstance(config_or_dir, str):
            raise ValueError('Loading an adapter config from a model path or hub is not supported.')
        if not isinstance(config_or_dir, LoraConfig):
            raise TypeError('config_or_dir must be a LoraConfig instance.')
        return deepcopy(config_or_dir)

    def _register_adapter(self, adapter_name: str, config: LoraConfig, **kwargs) -> None:
        """Register an already validated LoRA configuration in a free slot."""
        # ``task`` names the head this tenant trains. A tenant that names none takes the
        # deployment's default; a head-less task (causal_lm / embedding / generative_reranker)
        # binds no slot. Checked BEFORE any state mutation so a mismatched add leaves no
        # half-initialized tenant behind.
        task = kwargs.pop('task', None) or self._default_head_task
        task_head_loader = kwargs.pop('task_head_loader', None)
        # A tenant that names a task inherits the deployment's num_labels only when it IS the
        # deployment's task: a reranker / value tenant must not inherit a seq_cls default.
        num_labels = kwargs.pop('num_labels', self._default_num_labels if task == self._default_head_task else None)
        if task is not None and get_task_spec_obj(task).row().readout:
            self._bind_task_head_slot(adapter_name, task, num_labels, task_head_loader)
        else:
            kwargs.pop('num_labels', None)
        config = self.strategy.prepare_adapter_config(config, self.strategy.unwrap_model(self.model))
        # Limit the max peft version in pyproject.toml, in case any newer version opens some untested module grad.
        config.bias = 'none'
        config.init_lora_weights = False
        config.trainable_token_indices = None
        try:
            self.optimizer_group[adapter_name] = self._construct_default_optimizer_group()
            self.optimizer_group[adapter_name].adapter_name = adapter_name
            self.optimizer_group[adapter_name].adapter_config = config
            _gas_default = kwargs.get('gradient_accumulation_steps', 1)
            self.optimizer_group[adapter_name].gradient_accumulation_steps = _gas_default
            self._default_tokenizer = self.optimizer_group[adapter_name].template.processor
            self._ensure_target_parameter_lora_installed(config)
            self.multi_adapter.acquire_lora(tenant_adapter_name=adapter_name, config=config)
        except Exception:
            self.optimizer_group.pop(adapter_name, None)
            self._release_task_head_slot(adapter_name)
            raise

    @remote_function()
    def set_lr_scheduler(self, scheduler_cls: Union[Type[LRScheduler], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_lr_scheduler(scheduler_cls, **kwargs)

    @remote_function()
    def set_template(self, template_cls: Union[Type[template.Template], str], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_template(template_cls, **kwargs)

    @remote_function()
    def set_processor(self, processor_cls: Union[Type[InputProcessor], str, Callable], **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_processor(processor_cls, **kwargs)

    @remote_function(collect='first')
    def get_state_dict(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        return self.multi_adapter.get_state_dict(kwargs.get('adapter_name'))

    def _gather_ep_target_parameter_state(
        self,
        adapter_state: dict,
        adapter_name: str | None = None,
    ) -> dict:
        strategy = getattr(self, 'strategy', None)
        ep_fsdp_mesh = getattr(strategy, 'ep_fsdp_device_mesh', None) if strategy is not None else None
        ep_size = ep_fsdp_mesh['ep'].size() if ep_fsdp_mesh is not None else 1
        if ep_size <= 1:
            # CPU weights may still share storage with the live slot while an async save is pending.
            return {
                key: torch_util.to_local_tensor(value).detach().to('cpu', copy=True)
                for key, value in adapter_state.items()
            }

        ep_group = ep_fsdp_mesh['ep'].get_group()
        ep_target_keys = set()
        target_manager = getattr(self.multi_adapter, 'target_parameter_manager', None)
        if target_manager is not None:
            tenant_to_slot = getattr(target_manager, 'tenant_to_slot', None)
            expect_target_params = (
                adapter_name is None
                or not isinstance(tenant_to_slot, dict)
                or adapter_name in tenant_to_slot
            )
            if expect_target_params:
                for wrapper in getattr(target_manager, 'wrappers', ()):
                    if hasattr(wrapper.record.module, '_ep_local_start'):
                        ep_target_keys.add(f'{wrapper.peft_key_prefix}.lora_A.weight')
                        ep_target_keys.add(f'{wrapper.peft_key_prefix}.lora_B.weight')

        missing_ep_keys = sorted(ep_target_keys - adapter_state.keys())
        if missing_ep_keys:
            preview = ', '.join(missing_ep_keys[:5])
            raise KeyError(
                f'Expected EP-sharded target-parameter LoRA keys missing from adapter state '
                f'(adapter={adapter_name!r}, missing={len(missing_ep_keys)}: {preview}). '
                'Refusing to export ungathered rank-local expert shards.'
            )

        gathered_state = {}
        for key, value in adapter_state.items():
            local_tensor = torch_util.to_local_tensor(value)
            if key in ep_target_keys:
                local_tensor = local_tensor.contiguous().to(Platform.get_local_device())
                gathered = [torch.empty_like(local_tensor) for _ in range(ep_size)]
                dist.all_gather(gathered, local_tensor, group=ep_group)
                local_tensor = torch.cat(gathered, dim=0)
            gathered_state[key] = local_tensor.detach().to('cpu', copy=True)
        return gathered_state

    def _get_adapter_state_dict_for_save(self, adapter_name: str) -> dict:
        adapter_state = self.multi_adapter.get_state_dict(adapter_name)
        return self._gather_ep_target_parameter_state(adapter_state, adapter_name=adapter_name)

    def _get_adapter_state_dict_for_sync(self, adapter_name: str) -> dict:
        return self._get_adapter_state_dict_for_save(adapter_name)

    def _optimizer_param_name_mapping(self, adapter_name: str, optimizer: Optimizer) -> Dict[str, str]:
        """Map the tenant's physical names to checkpoint-stable ones: its LoRA slot to the PEFT
        ``default`` name, its head slot leaf to ``task_head.`` (a re-add after remove() may bind a
        different physical slot)."""
        tenant = self.multi_adapter.find_lora_by_tenant(adapter_name)
        physical_token = f'.{tenant.adapter_name}.'
        checkpoint_token = f'.{CHECKPOINT_ADAPTER_NAME}.'
        head_prefix = self.task_head_slots.leaf_prefix(adapter_name) if self.task_head_slots is not None else None
        mapping = {}
        for group in optimizer.param_groups:
            for name in group.get('param_names', []):
                checkpoint_name = name.replace(physical_token, checkpoint_token)
                if head_prefix is not None and name.startswith(head_prefix):
                    checkpoint_name = f'task_head.{name[len(head_prefix):]}'
                if checkpoint_name != name:
                    mapping[name] = checkpoint_name
        return mapping

    def _task_head_state(self, adapter_name: Optional[str]) -> Dict[str, Any]:
        """The bound tenant's head weights out of its slot, under slot-independent
        'task_head.' keys; the LoRA base writes through the peft path and never sees
        the head."""
        return self.task_head_slots.export_state(
            adapter_name, self._task_head_host(), self.multi_adapter._read_param_tensor) if (
                self.task_head_slots is not None) else super()._task_head_state(adapter_name)

    def _restore_task_head_state(self, adapter_name: Optional[str], state: Dict[str, Any]) -> None:
        """Restore a ``_task_head_state`` snapshot into the tenant's currently bound
        slot, in place. An empty snapshot passes (a rank without slots, a head-less
        checkpoint); a non-empty snapshot for a tenant that bound no head is a mismatched
        checkpoint that would silently lose the trained head -- fail loudly instead."""
        if not state:
            return
        if self.task_head_slots is None:
            super()._restore_task_head_state(adapter_name, state)
            return
        self.task_head_slots.import_state(
            adapter_name, self._task_head_host(), state, self.multi_adapter._write_param_tensor)

    # lazy_collect=False: see TransformersModel.save -- a checkpoint write the caller acts on immediately
    # must block until it lands, or the run's final save is torn down with the actor before writing.
    @remote_function(collect='first', lazy_collect=False)
    def save(self, name, output_dir: Optional[str] = None, interval=1, **kwargs):
        adapter_name = kwargs.get('adapter_name')
        self._check_adapter_valid(adapter_name)
        self._lazy_wrap_model()
        with self._adapter_context(adapter_name), self.multi_adapter.save_context(adapter_name):
            checkpoint_dir = super().save(name, output_dir, interval, **kwargs)
        if dist.is_initialized():
            dist.barrier()
        return checkpoint_dir

    def _load_rng_state(self, rng_path):
        # The global RNG is shared across tenants (same rule as the Megatron multi-LoRA host): a
        # resume must not re-seed the stream the other active adapters draw their dropout from.
        logger.warning('Skipping RNG state restoration in multi-tenant mode. The global RNG is shared '
                       'across tenants; restoring it would change other active adapters\' dropout stream. '
                       'Stochastic ops will not replay the source run.')

    @remote_function()
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs):
        adapter_name = kwargs.get('adapter_name')
        self._check_adapter_valid(adapter_name)
        # Establish the synchronized reset basis before checkpoint weights can
        # replace it, including when load is the first model operation.
        self._lazy_wrap_model()
        with self._adapter_context(adapter_name), self.multi_adapter.save_context(adapter_name):
            load_optimizer = kwargs.get('load_optimizer', False)
            if output_dir is None:
                if os.path.exists(name):
                    checkpoint_dir = name
                else:
                    token = kwargs.pop('token', None)
                    checkpoint_dir = HubOperation.download_model(name, token=token)
            else:
                checkpoint_dir = os.path.join(output_dir, name)
            model = self.strategy.unwrap_model(self.model)
            if isinstance(model, PeftModel):
                # Load to CPU to avoid safetensors device issues in Ray environment
                adapter_weights = load_peft_weights(checkpoint_dir, device='cpu')
                self.multi_adapter.set_state_dict(adapter_name, adapter_weights)
            self._load_task_head_checkpoint(checkpoint_dir, adapter_name)

            if load_optimizer:
                self._restore_training_state(checkpoint_dir, adapter_name=adapter_name)
        if dist.is_initialized():
            dist.barrier()

    @remote_function()
    def set_grad_scaler(self, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().set_grad_scaler(**kwargs)

    @remote_function()
    def add_metric(self, metric_cls: Union[Metric, str], is_training: Optional[bool] = None, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        super().add_metric(metric_cls, is_training, **kwargs)

    @remote_function(collect='first', lazy_collect=False)
    def calculate_metric(self, is_training, **kwargs):
        self._check_adapter_valid(kwargs.get('adapter_name'))
        return super().calculate_metric(is_training, **kwargs)

    @remote_function()
    def remove_adapter(self, adapter_name: str):
        if adapter_name in self.optimizer_group:
            self.optimizer_group.pop(adapter_name)
        self.multi_adapter.release_lora(adapter_name)
        self._release_task_head_slot(adapter_name)

    def _get_nb_trainable_parameters(self, adapter_name, model):
        with self._adapter_context(adapter_name):
            return self.multi_adapter.get_nb_trainable_parameters(adapter_name)

    def _get_trainable_parameters_example(self, adapter_name, model):
        with self._adapter_context(adapter_name):
            return self.multi_adapter.get_trainable_parameters_example(adapter_name)

    def _get_trainable_parameters(self, adapter_name):
        with self.multi_adapter.adapter(adapter_name) as real_adapter_name:
            params = super()._get_trainable_parameters(real_adapter_name)
        # The base pattern only matches ``.lora_<x>.<adapter>.`` names, so a bound
        # ``task_head_slot_<i>.<kind>`` leaf would silently miss the optimizer -- the head
        # computes gradients that never update, and every "training moved the output" signal
        # comes from the LoRA alone. Slot names stay slot-physical on purpose (the optimizer
        # references the wrapped parameter objects); checkpoints translate them back with
        # the slot-independent ``task_head.`` keys.
        if self.task_head_slots is None:
            return params
        head = self.task_head_slots.head_of(adapter_name, self._task_head_host())
        if head is not None:
            prefix = self.task_head_slots.leaf_prefix(adapter_name)
            for name, param in head.named_parameters():
                if param.requires_grad:
                    # ``leaf_prefix`` already ends with a dot.
                    params[f'{prefix}{name}'] = param
        return params
